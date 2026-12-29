"""Grade learned exit and fixed-duration option termination on the same native scenes."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"recovery_integration_eval"))
from common import paired
from workflow import original,read,sha

def measures(path,target_index=None):
    with np.load(path) as d:
        if "grasp" in d:g=d["grasp"];z=d["rise"]
        else:
            i=int(d["truth_target"]);g=d["truth_grasp"][:,i];z=d["truth_rise"][:,i]
        return dict(goal=int(d["success"]),lift=int((g&(z>=.025)).any()),calls=len(d["launch"]),
                    prefix_pixels=int(d["front_prefix_differences"]) if "front_prefix_differences" in d else 0)

def main(root):
    deck=root/"handoff";lock=read(deck/"decision_lock.json");assert lock["choices"]==sha(deck/"decisions.json")
    spec=read(deck/"protocol.json");clocks=read(deck/"decisions.json")["rows"];training=read(deck/"source_manifest.json")["returns"]
    arms=("carry","exit_15","exit_55")
    source_totals={m:sum(v[m] for v in training.values()) for m in arms}
    constant=max(arms,key=lambda m:source_totals[m])
    rows=[]
    for r in spec["rows"]:
        if r["split"]!="test":continue
        rid=r["id"];values={m:measures(original(root,"test",rid) if m=="carry" else deck/"test"/m/(rid+".npz")) for m in arms}
        ordinary=measures(root/"native/test/sealed"/(rid+"_carry.npz"))
        with np.load(original(root,"test",rid)) as p:
            first=str(p["initial"]);a=p["a"];fork=int(p["fork"]);under=p["q"];old=values["carry"]
        for m,delay in (("exit_15",15),("exit_55",55)):
            with np.load(deck/"test"/m/(rid+".npz")) as z:
                t=int(z["release"]);prefix=t if t>=0 else len(a)
                assert str(z["initial"])==first and np.array_equal(z["a"][:prefix],a[:prefix])
                assert np.array_equal(z["q"][:min(prefix+1,len(under))],under[:min(prefix+1,len(under))])
                assert t<0 or t==fork+delay
                if t<0:assert old["goal"]==values[m]["goal"]
        choices={m:clocks[rid][m]["choice"] for m in ("signed","direct")}
        values.update({m:values[c] for m,c in choices.items()})
        values.update(ordinary=ordinary,source_constant=values[constant])
        rows.append(dict(id=rid,task=r["task_name"],heldout=r["meta"]["heldout"],mode=r["mode"],arms=values,choices=choices))
    groups={}
    for group,subset in (("all",rows),("enrolled",[r for r in rows if not r["heldout"]]),("withheld",[r for r in rows if r["heldout"]])):
        metrics={k:{m:sum(r["arms"][m][k] for r in subset) for m in subset[0]["arms"]} for k in ("goal","lift","calls")}
        comps={}
        for a,b in (("signed","direct"),("signed","carry"),("signed","source_constant"),("signed","ordinary"),("direct","carry"),("exit_15","carry"),("exit_55","carry")):
            comps[a+"_vs_"+b]=paired([r["arms"][a]["goal"] for r in subset],[r["arms"][b]["goal"] for r in subset],[r["task"] for r in subset])
        groups[group]=dict(n=len(subset),**metrics,comparisons=comps,
            hindsight=sum(max(r["arms"][m]["goal"] for m in arms) for r in subset),
            visual_prefix_differences=sum(r["arms"][m]["prefix_pixels"] for r in subset for m in arms[1:]))
    payload=dict(groups=groups,rows=rows,decision_lock=sha(deck/"decision_lock.json"),source_totals=source_totals,source_constant=constant)
    (deck/"summary.json").write_text(json.dumps(payload,indent=2)+"\n");print(groups["all"]["goal"])

if __name__=="__main__":main(Path(sys.argv[1]))
