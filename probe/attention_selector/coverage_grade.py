"""Grade precommitted native choices, preserving each worker's own counterfactual table."""
from pathlib import Path

import numpy as np

from coverage_data import COVERAGE, NATIVE, OUT, STUDY, load_sensors, read_native
from coverage_protocol import MODES, REGIMES
from data import read
from features import top
from protocol import BASE, save, sha
from score import Paired, auroc


def summarize_coordinates(cases, exposed):
    by_task = {}
    for case in cases:
        if not case["reached"]:
            continue
        with np.load(exposed / (case["id"]+".npz"), allow_pickle=False) as v:
            # The physical simulation stores end-effector translation in metres.
            q = np.asarray(v["q"], float)[:3]
            by_task.setdefault((case["suite"],case["task"]), {})[case["pulse"]] = q
    result = {}
    for sign in (-1, 1):
        pairs = [group[sign] - group[0] for group in by_task.values() if 0 in group and sign in group]
        if pairs:
            mm = np.stack(pairs)*1000
            result[str(sign)] = dict(pairs=len(pairs), median_xyz_mm=np.median(mm,axis=0).tolist(),
                                     median_norm_mm=float(np.median(np.linalg.norm(mm,axis=1))))
    return result


def grade_panel(panel):
    combined = read(COVERAGE/"combined_lock.json")
    d = COVERAGE/panel
    assert sha(d/"decision_lock.json") == combined[panel]
    lock = read(d/"decision_lock.json")
    assert sha(d/"decisions.json") == lock["decisions"]
    assert combined["weights_lock"] == lock["weights_lock"] == sha(COVERAGE/"models/weights_lock.json")
    choices = read(d/"decisions.json")
    _, cases, inputs = load_sensors(panel)
    assert inputs == lock["observed"]
    folder = BASE/"native/forks/disturbed" if panel == "original_disturbed" else NATIVE/"test"
    arms = ["carry",*choices["options"]]
    if panel == "arrival_test":
        arms.append("stale")
    rows, reward_receipts = read_native(folder,cases,arms)
    ids = np.array([c["id"] for c in cases])
    assert list(ids) == choices["ids"]
    rows = [rows[k] for k in ids]
    goals = np.array([[r["arms"][a]["goal"] for a in arms] for r in rows],int)
    assert np.isin(goals,(0,1)).all()
    costs = {}
    # Canonical producer emits these four fields; auxiliary dynamic counts are
    # retained whenever physically recorded for every alternative.
    for field in ("steps","pi_calls","passes","inspections","extra_queries","cached_passes",
                  "arrival_passes","stale_passes","new_camera_passes","adapter_frame_encodes"):
        if all(field in r["arms"][a] for r in rows for a in arms):
            costs[field] = np.array([[r["arms"][a][field] for a in arms] for r in rows],int)
    assert set(("steps","pi_calls","passes","inspections")) <= set(costs)
    task = np.array([str(c["suite"])+"_"+str(c["task"]) for c in cases])
    suite = np.array([str(c["suite"]) for c in cases])
    pulse = np.array([c["pulse"] for c in cases])
    reached = np.array([c["reached"] for c in cases])
    strict = reached & np.array([r["strict"] for r in rows])
    assert list(ids[reached]) == choices["reached_ids"]
    result = dict(endpoint_lock=reward_receipts, choice_lock=combined[panel], arms=arms, n=len(rows),
                  reached=int(reached.sum()), strict=int(strict.sum()), strict_exclusions=ids[reached & ~strict].tolist(),
                  measured_hand_change=summarize_coordinates(cases,folder/"exposed"), panels={})
    masks = dict(all=np.ones(len(rows),bool),strict=strict,short=strict & (suite!="10"),long=strict & (suite=="10"))
    masks.update({f"pulse_{s}":strict & (pulse==s) for s in (-1,0,1)})
    source_options = choices["options"]
    for name,mask in masks.items():
        ix = np.flatnonzero(mask)
        if not len(ix):
            continue
        cluster = Paired(task[ix])
        y = goals[ix]
        raw = y[:,0]
        per_task = {t:dict(n=int(sum(task[ix]==t)), by_arm=y[task[ix]==t].sum(0).tolist()) for t in sorted(set(task[ix]))}
        item = dict(n=len(ix),tasks=len(per_task),per_task=per_task,always_goals=dict(zip(arms,map(int,y.sum(0)))),
                    task_prefix_discordant=int((np.ptp(y,axis=1)>0).sum()),oracle_any=int(y.max(1).sum()),
                    by_option={})
        for a,option in enumerate(arms[1:],1):
            actual_source = "arrival" if option=="stale" else option
            assert actual_source in source_options
            delta = y[:,a]-raw
            policies, contrasts, value_by_key = {}, {}, {}
            for regime in REGIMES:
                for mode in MODES:
                    key = "/".join((regime,mode,actual_source))
                    score = np.zeros(len(rows),float)
                    score[reached] = choices["scores"][key]
                    for rule in ("rank25","rank50","rank75","threshold25","threshold50","threshold75",
                                 "online25","online50","online75","positive"):
                        if name not in ("all","strict") and rule!="rank50":
                            continue
                        take = np.array(choices["choices"][key+"/"+rule],bool)[ix]
                        if name=="strict" and rule.startswith("rank"):
                            # Strictness can be established only after checking branch parity.
                            # Rank fixed pre-outcome scores again on the shared strict mask.
                            take = top(score[ix],ids[ix],int(rule[4:])/100)
                        policy_key = "/".join((regime,mode,rule))
                        g = np.where(take,y[:,a],raw)
                        if rule=="rank50":
                            value_by_key[regime,mode] = g
                        values=dict(goals=int(g.sum()),uses=int(take.sum()),
                                    gains=int(np.sum(g>raw)),losses=int(np.sum(g<raw)))
                        if rule=="rank50" or name=="all":
                            values["cost"]={k:int(np.where(take,v[ix,a],v[ix,0]).sum()) for k,v in costs.items()}
                        if rule=="rank50":
                            values["against_carry"]=cluster.differences(g,raw)
                            included=reached[ix]
                            values["rescue_auc"]=auroc(delta[included]>0,score[ix][included])
                        policies[policy_key]=values
            for regime in REGIMES:
                for mode in ("turn","common_turn"):
                    contrasts[regime+"/"+mode+"_vs_latest"]=cluster.differences(value_by_key[regime,mode],value_by_key[regime,"latest"])
            for mode in MODES:
                for regime in ("shift_equal","mix_equal","both_expanded"):
                    contrasts[regime+"_vs_clean/"+mode]=cluster.differences(value_by_key[regime,mode],value_by_key["clean_equal",mode])
            hash_take=np.array(choices["choices"]["hash/"+actual_source+"/50"],bool)[ix]
            if name=="strict":
                hash_take=top(np.zeros(len(ix)),ids[ix],.5,"blind-fixed-1")
            item["by_option"][option]=dict(physical=dict(rescues=int(np.sum(delta>0)),harms=int(np.sum(delta<0)),
                  ties=int(np.sum(delta==0))), hash_goals=int(np.where(hash_take,y[:,a],raw).sum()),
                  hash_uses=int(hash_take.sum()), policies=policies, paired_half_budget=contrasts)
        result["panels"][name]=item
    save(d/"results.json",result)
    return result


def cross_worker():
    selected = []
    opts = ("carry","extra_pass","refresh")
    cases = read(OUT/"disturbed/enrolled.json")
    for panel,folder in (("original_disturbed",BASE/"native/forks/disturbed"),("arrival_test",NATIVE/"test")):
        assert read(COVERAGE/panel/"results.json")["choice_lock"]==read(COVERAGE/"combined_lock.json")[panel]
        table=read(folder/"rewards.json")
        if isinstance(table,dict):
            table=table["rows"]
        selected.append({r["id"]:r for r in table})
    a,b=selected
    keys=set(a)&set(b)
    assert len(keys)==len(cases)==66
    compared={}
    raw_a=BASE/"native/raw/disturbed"
    raw_b=STUDY/"native/raw/test"
    different={}
    key_times={r["id"]:r["fork"] for r in cases}
    for cid in sorted(keys):
        with np.load(raw_a/(cid+"__carry.npz"),allow_pickle=False) as aa, np.load(raw_b/(cid+"__carry.npz"),allow_pickle=False) as bb:
            end=min(key_times[cid],int(aa["steps"]),int(bb["steps"]))
            checks={}
            for key in ("initial","fork_state","reached"):
                checks[key]=np.array_equal(aa[key],bb[key])
            for key in ("q","front_hash","wrist_hash","a","slot"):
                length=end+int(key in ("q","front_hash","wrist_hash"))
                checks[key]=np.array_equal(aa[key][:length],bb[key][:length])
            for key,clock in (("seeds","pi_ticks"),("proposals","pi_ticks"),("plans","plan_ticks")):
                checks[key]=np.array_equal(aa[key][aa[clock]<end],bb[key][bb[clock]<end])
            for key,result in checks.items():
                slot=compared.setdefault(key,dict(compared=0,equal=0))
                slot["compared"]+=1
                slot["equal"]+=int(result)
            if not all(checks.values()):
                different[cid]=[key for key,v in checks.items() if not v]
    out=dict(cases=len(keys),exact_prefixes=len(keys)-len(different), differing_prefixes=different, observed_prefix_fields=compared,
             goals_agree={t:sum(a[k]["arms"][t]["goal"]==b[k]["arms"][t]["goal"] for k in keys) for t in opts})
    save(COVERAGE/"cross_worker.json",out)


if __name__=="__main__":
    for cohort in ("original_disturbed","arrival_test"):
        grade_panel(cohort)
    cross_worker()
