"""Verify ACT actuation parity and estimate paired task outcomes on the frozen roster."""
import json
import sys
from pathlib import Path
import numpy as np


def contrasts(group, a, b):
    delta = [int(r["arms"][a]["goal"]) - int(r["arms"][b]["goal"]) for r in group]
    tasks = sorted({r["task"] for r in group})
    per_task = [np.mean([v for r,v in zip(group,delta) if r["task"]==t]) for t in tasks]
    sample = np.random.default_rng(43011).choice(per_task,(20000,len(tasks))).mean(1)
    return dict(first=a,second=b,wins=delta.count(1),losses=delta.count(-1),net_pp=100*float(np.mean(delta)),
                task_interval_pp=(100*np.quantile(sample,[.025,.975])).tolist())


def main(root):
    proto=json.loads((root/"protocol.json").read_text())
    rows=[]
    for case in proto["rows"]:
        record=dict(id=case["id"],task=case["task_name"],init=case["init"],mode=case["mode"],arms={})
        base=None
        for arm in proto["methods"]:
            with np.load(root/"rollouts"/(case["id"]+"_"+arm+".npz")) as f:
                state=(str(f["initial"]),str(f["phys"][0]),str(f["hash_front"][0]))
                first=f["proposal"][0].copy()
                if base is None:base=(state,first)
                assert base[0]==state and np.array_equal(base[1],first),(case["id"],arm)
                cmd,expected=f["a"],f["nominal"]
                launch=f["launch"]
                assert np.array_equal(launch,np.arange(0,len(cmd),10))
                assert np.array_equal(expected[launch],cmd[launch])
                assert np.array_equal(cmd[:,3:],expected[:,3:])
                if arm=="base":assert np.array_equal(cmd,expected)
                do=np.linalg.norm(cmd[:,:3]-expected[:,:3],axis=-1)
                record["arms"][arm]=dict(goal=bool(f["success"]),held_lift=bool((f["grasp"] & (f["rise"]>=.025)).any()),
                       steps=len(cmd),calls=len(launch),changed_ticks=int((do>1e-6).sum()),mean_correction=float(do.mean()),
                       mean_path_error_mm=float(np.linalg.norm(f["error"],axis=1).mean()*1000))
        rows.append(record)
    panels={}
    for name in ("all","nominal","slip"):
        group=[r for r in rows if name=="all" or r["mode"]==name]
        panels[name]=dict(n=len(group),goals={a:sum(r["arms"][a]["goal"] for r in group) for a in proto["methods"]},
                 lifts={a:sum(r["arms"][a]["held_lift"] for r in group) for a in proto["methods"]},
                 comparisons=[contrasts(group,a,b)for a,b in (("live_feedback","base"),("live_feedback","predicted_feedback"),("predicted_feedback","base"))])
    (root/"summary.json").write_text(json.dumps(dict(panels=panels,rows=rows,calibration=json.loads((root/"calibration.json").read_text())),indent=2)+"\n")
    print(json.dumps({k:v["goals"] for k,v in panels.items()}))


if __name__=="__main__":main(Path(sys.argv[1]))
