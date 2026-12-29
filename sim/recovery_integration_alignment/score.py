"""Compare learned targeting and its two source-annotation controls in real simulation."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def score(root):
    spec=json.loads((root/"protocol.json").read_text());fit=json.loads((root/"fit.json").read_text())
    assert hashlib.sha256((root/"fits.npz").read_bytes()).hexdigest()==fit["sha256"]
    rows=[]
    for r in spec["test"]:
        k=r["id"];arms={};first=None
        with np.load(root/"test"/(k+"_annotated.npz")) as t:teacher=t["offset"]
        for rule in spec["arms"]:
            with np.load(root/"test"/(k+"_"+rule+".npz")) as z:
                d=int(z["decision"]);n=len(z["actions"])
                # Everyone opens and lifts for eight ticks before comparing their targets.
                physical=(str(z["initial"]),str(z["prefix"]),z["actions"][:d+8].copy(),z["q"][:d+9].copy())
                if first is None:first=physical
                assert physical[:2]==first[:2] and np.array_equal(physical[2],first[2]) and np.array_equal(physical[3],first[3]),(k,rule)
                arms[rule]=dict(goal=int(z["success"]),lift=bool((z["grasp"]&(z["height"]>=.025)).any()),
                   offset_mm=(z["offset"]*1000).tolist(),teacher_error_mm=float(np.linalg.norm(z["offset"]-teacher)*1000),steps=n)
        rows.append(dict(id=k,task=r["task_name"],heldout=bool(r["heldout"]),mode=r["mode"],arms=arms))
    panels={}
    for name,group in (("all",rows),("source_instructions",[r for r in rows if not r["heldout"]]),
                       ("new_instructions_with_reference",[r for r in rows if r["heldout"]])):
        goals={a:sum(r["arms"][a]["goal"]for r in group)for a in spec["arms"]}
        tasks=sorted({r["task"] for r in group})
        contrasts=[]
        for a,b in (("annotated","zero"),("gaussian","zero"),("imitation","zero"),("imitation","gaussian"),("return_weighted","imitation"),("return_weighted","annotated")):
            diff=[r["arms"][a]["goal"]-r["arms"][b]["goal"]for r in group]
            cluster=[np.mean([g for g,r in zip(diff,group)if r["task"]==t]) for t in tasks]
            bootstrap=np.random.default_rng(76831).choice(cluster,(20000,len(cluster))).mean(1)
            contrasts.append(dict(first=a,second=b,wins=diff.count(1),losses=diff.count(-1),
                                  net_pp=100*float(np.mean(diff)),task_interval_pp=(100*np.quantile(bootstrap,[.025,.975])).tolist()))
        panels[name]=dict(n=len(group),goals=goals,comparisons=contrasts,
             teacher_median_error_mm={a:float(np.median([r["arms"][a]["teacher_error_mm"] for r in group]))for a in spec["arms"]})
    (root/"summary.json").write_text(json.dumps(dict(panels=panels,rows=rows,source_fit=fit),indent=2)+"\n")
    print(json.dumps({k:v["goals"]for k,v in panels.items()}))


if __name__=="__main__":score(Path(sys.argv[1]))
