"""Score the jointly learned actuator views, including every paired success disagreement."""
from itertools import combinations
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    out=importlib.util.module_from_spec(spec);spec.loader.exec_module(out)
    return out


def field_class(t):
    text=str(t["task_name"]).lower();targets=len(t["terminals"])
    if "drawer"in text:return "drawer_and_movable" if targets else "drawer_only"
    if "push"in text:return "push"
    return "other_movable" if targets else "other_fixture"


def physical_prefix(a,b,same_actor):
    n=min(len(a["a"]),len(b["a"]));delta=a["a"][:n]!=b["a"][:n]
    where=np.flatnonzero(delta.any(1));t=int(where[0])if len(where)else n
    qa=np.concatenate([a["q"],a["end_q"][None]]);qb=np.concatenate([b["q"],b["end_q"][None]])
    ia=np.r_[a["img"],a["end_img"].reshape(1)];ib=np.r_[b["img"],b["end_img"].reshape(1)]
    exact=np.array_equal(a["start"],b["start"])and np.array_equal(qa[:t+1],qb[:t+1])and np.array_equal(ia[:t+1],ib[:t+1])
    if same_actor:
        j=min(np.count_nonzero(a["ticks"]<=t),np.count_nonzero(b["ticks"]<=t))
        exact=exact and all(np.array_equal(a[k][:j],b[k][:j])for k in ("raw_plan","ema_plan"))
    if not len(where):exact=exact and len(a["a"])==len(b["a"])and a["end"]==b["end"]
    fields=np.flatnonzero(delta[t]).tolist() if len(where)else []
    return dict(exact=bool(exact),first_applied_difference=t if len(where)else None,same_control_ticks=t,
                differing_coordinates=fields,same_actor=bool(same_actor))


def summarize(root):
    area=root/"joint_fit";sys.path.insert(0,str(root/"code"));from protocol import checksum,save
    base=load_module("common_score",root/"code/score.py")
    channels=load_module("common_channel_metrics",root/"channels/code/score.py")
    p=json.loads((area/"protocol.json").read_text());lock=json.loads((area/"native_lock.json").read_text())
    mode_names=p["conditions"];modes={};receipts={};rows=[];mismatches=[]
    for c in p["cases"]:
        k=base.key(c);trace={};derived={};cls=None
        for arm in mode_names:
            f=area/"native"/(k+"_"+arm+".npz");receipts[f.stem]=checksum(f)
            with np.load(f)as v:
                assert v["protocol"]==checksum(area/"protocol.json") and v["native_lock"]==checksum(area/"native_lock.json")
                want=lock["weights"][f"{str(v['condition'])}_{c['seed']}"] if arm.startswith("trained")else checksum(root/"inputs"/f"ema_{c['seed']}.pt")
                assert v["actor"]==want and v["mode"]==arm and v["roster"]==c["roster"]
                b={n:v[n]for n in v.files if n!="rgb"};trace[arm]=b;derived[arm]=channels.measures(b)
                if cls is None:cls=field_class(b)
                assert cls==field_class(b)
                if cls=="drawer_only" or cls=="drawer_and_movable":
                    names=b["fixtures"].tolist();idx=[i for i,name in enumerate(names)if "cabinet" in name.lower() or "drawer"in name.lower()]
                    contact=b["fixed_finger"][:,idx].any((1,2))if idx else np.zeros(len(b["a"])+1,bool)
                    derived[arm]["drawer_fixture_contact"]=int(contact.any())if idx else None
                else:derived[arm]["drawer_fixture_contact"]=None
                derived[arm]["achieved_clauses"]=b["clauses"][-1].astype(int).tolist()
                solved=bool(b["success"]);d=derived[arm]
                if solved:stage="completed"
                elif not d["target_eligible"]:stage="fixture goal unfinished"
                elif not d["target_touch"]:stage="no named-target touch"
                elif not d["target_grasp"]:stage="named-target touch without bilateral grasp"
                elif not d["held_lift"]:stage="bilateral grasp without simultaneous held lift"
                else:stage="held lift without task completion"
                d["last_stage"]=stage
        pairs={}
        for a,b in combinations(mode_names,2):
            report=physical_prefix(trace[a],trace[b],trace[a]["actor"]==trace[b]["actor"])
            pairs[a+" vs "+b]=report
            if not report["exact"]:mismatches.append((k,a,b))
        rows.append(dict(**c,key=k,task_class=cls,modes=derived,pairs=pairs))
    metrics=("success","both_pads_near20","target_touch","target_grasp","held_lift","target_rise","drawer_fixture_contact","wrong_grasp")
    stats={};contrasts={};disagreements=[]
    def gather(tag,rr):
        stats[tag]={};contrasts[tag]={}
        for a in mode_names:
            stats[tag][a]={}
            for m in metrics:
                use=[r for r in rr if r["modes"][a][m] is not None]
                stats[tag][a][m]=base.stats(use,[r["modes"][a][m]for r in use])
            stages={}
            for r in rr:
                d=r["modes"][a];stage=d["last_stage"];stages[stage]=stages.get(stage,0)+1
            stats[tag][a]["stages"]=stages
            stats[tag][a]["attempts"]=len(rr)
            selected=[r["modes"][a]for r in rr]
            for k in ("slots","queries","candidate_jaw_disagreements","contact_queried","target_contact_jaw_flips"):
                stats[tag][a][k]=sum(v[k]for v in selected)
        if not rr:return
        for a,b in combinations(mode_names,2):
            name=a+" minus "+b;contrasts[tag][name]={}
            for m in metrics:
                keep=[r for r in rr if r["modes"][a][m]is not None];values=[r["modes"][a][m]-r["modes"][b][m]for r in keep]
                contrasts[tag][name][m]=dict(estimate=base.stats(keep,values),wins=values.count(1),losses=values.count(-1),ties=values.count(0))
    for seed in (11,22,None):
        rr=[r for r in rows if seed is None or r["seed"]==seed];scope="both" if seed is None else str(seed)
        primary=[r for r in rr if r["roster"]=="primary"]
        gather(scope+"/primary",primary)
        for cls in sorted(set(r["task_class"]for r in primary)):
            gather(scope+"/"+cls,[r for r in primary if r["task_class"]==cls])
        gather(scope+"/drawer_supplement",[r for r in rr if r["roster"]=="drawer_supplement"])
        gather(scope+"/all_drawer_only",[r for r in rr if r["task_class"]=="drawer_only"])
    for r in rows:
        outcomes={a:int(r["modes"][a]["success"])for a in mode_names}
        if len(set(outcomes.values()))>1:
            disagreements.append(dict(case=r["key"],task=r["modes"][mode_names[0]]["task_name"],task_class=r["task_class"],roster=r["roster"],outcomes=outcomes,
                                      terminal_stages={a:r["modes"][a]["last_stage"]for a in mode_names}))
    assert len(receipts)==400 and len(rows)==80
    save(area/"rows.json",rows);save(area/"disagreements.json",disagreements)
    save(area/"scores.json",dict(trajectories=len(receipts),primary_trajectories=sum(r["roster"]=="primary"for r in rows)*len(mode_names),
         positive_prefixes=sum(v["same_control_ticks"]>0 for r in rows for v in r["pairs"].values()),same_weight_prefixes=sum(v["same_actor"]for r in rows for v in r["pairs"].values()),ticks=sum(v["steps"]for r in rows for v in r["modes"].values()),queries=sum(v["queries"]for r in rows for v in r["modes"].values()),mismatches=mismatches,
         prefix_controls=sum(v["same_control_ticks"]for r in rows for v in r["pairs"].values()),prefix_comparisons=sum(len(r["pairs"])for r in rows),
         totals=stats,paired=contrasts,files=receipts,disagreement_cases=len(disagreements)))

if __name__=="__main__":
    summarize(Path(sys.argv[1]))
