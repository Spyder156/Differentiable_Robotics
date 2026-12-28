"""Validate common native reaches before measuring what the trained correction changes."""
import json
import numpy as np
from score_recovery import R,contrast,summarize_path


def main():
    d=R/"tracking";proto=json.loads((d/"protocol.json").read_text());lock=json.loads((d/"decision_lock.json").read_text())
    rows=[json.loads(v) for v in (d/"manifest.jsonl").read_text().splitlines() if json.loads(v)["split"]=="test"]
    paths={};live=[];common=0;disturbance={}
    for r in rows:
        uid=r["id"];rec={};actions={}
        with np.load(d/"prefix/test"/(uid+".npz")) as f:expected={k:str(f[k]) for k in ("initial","fork","reobserve")}
        runs=proto["actions"]+(["live"] if r["init"]==43 and r["mode"] in ("nominal","offset_far","slip") else [])
        for arm in runs:
            folder="live" if arm=="live" else "paths"
            with np.load(d/folder/"test"/(uid+"_"+arm+".npz")) as f:
                assert str(f["initial"])==expected["initial"] and str(f["fork"])==expected["fork"],(uid,arm)
                go=int(f["go"]);a=f["actions"];s=summarize_path(f,go)
                if arm=="current":
                    j=int(f["truth_target"]);position=f["truth_positions"];right=min(go+8,len(position)-1)
                    disturbance[uid]=float(np.linalg.norm(position[right,j,:2]-position[0,j,:2])*1000)
                if s["calls"]:assert str(f["reobserve"])==expected["reobserve"]
                s.update(weights=f["weights"].tolist(),delta=f["delta"].tolist())
                rec[arm]=s;actions[arm]=a
                if arm=="live":
                    actual="learned" if s["calls"] else "carry"
                    ideal="learned" if lock["choices"]["prefix_all"][uid] else "carry"
                    live.append(dict(id=uid,actual=actual,selected=ideal,match=actual==ideal,goal=s["goal"],
                         selected_goal=rec[ideal]["goal"],same_commands=np.array_equal(actions[ideal],a),live_score=json.loads(str(f["online_score"]))))
        for arm in runs:
            if arm=="carry":continue
            assert np.array_equal(actions[arm][:go],actions["carry"][:go]),(uid,arm)
            if rec[arm]["calls"]:assert np.array_equal(actions[arm][:go+8],actions["current"][:go+8]),(uid,arm,"retreat")
            common+=go
        paths[uid]=rec
    assert len(live)==27 and len(rows)==90
    subsets={"all":rows,"novel_instruction":[r for r in rows if r["heldout"]],"familiar":[r for r in rows if not r["heldout"]]}
    subsets["no_force_pulse"]=[r for r in rows if r["mode"]!="slip"]
    subsets["object_moved_at_most_50mm"]=[r for r in rows if disturbance[r["id"]]<=50]
    subsets["object_moved_over_180mm"]=[r for r in rows if disturbance[r["id"]]>180]
    for mode in sorted(set(r["mode"] for r in rows)):subsets[mode]=[r for r in rows if r["mode"]==mode]
    counts={};effects={}
    for pop,rr in subsets.items():
        ids=[r["id"] for r in rr];tasks=np.array([r["task_name"] for r in rr]);values={};counts[pop]={}
        for method,calls in lock["choices"].items():
            for arm in proto["actions"][1:]:
                name=method+"_"+arm;selected=[arm if calls[k] else "carry" for k in ids]
                result=[paths[k][w] for k,w in zip(ids,selected)]
                values[name]={e:np.array([j[e] for j in result]) for e in ("goal","named_placement","acquired_after_decision")}
                counts[pop][name]=dict(n=len(ids),goals=int(values[name]["goal"].sum()),requests=sum(bool(calls[k]) for k in ids),actual=sum(j["calls"] for j in result))
        effects[pop]={}
        for name,xx in values.items():
            effects[pop][name]={}
            for base in ("never_current","always_initial","always_current","always_bounded","prefix_all_current","prefix_all_initial","prefix_state_learned","equal_count_hash_learned"):
                effects[pop][name][base]={e:contrast(v,values[base][e],tasks) for e,v in xx.items()}
    info=dict(physical_target_motion_mm_at_reobservation=disturbance,physical_test_paths=450,physical_live_paths=27,common_predecision_action_checks=common,policies=counts,paired=effects,live=live,paths=paths)
    dest=d/"outcomes.json";tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(info,indent=1,allow_nan=False)+"\n");tmp.replace(dest)
    print("Original versus learned visual action after the same decision",counts["all"]["always_current"],counts["all"]["always_learned"],flush=True)

if __name__=="__main__":main()
