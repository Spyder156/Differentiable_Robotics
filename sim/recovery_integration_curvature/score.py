"""Compare fixed full-dimensional curvature and conditional readouts with the same actuator."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"recovery_integration_eval"))
from common import paired
from flow import read,sha

KINDS=("energy","context_turn","context_direct")

def option_labels(root,rid):
    out={}
    for label,method in (("carry","carry"),("early","early_active"),("late","late_active"),("global_signed","signed"),("global_direct","direct")):
        if label=="carry":p=root/"native/test/sealed"/(rid+"_carry.npz")
        else:p=root/"native/intent/test"/method/(rid+".npz")
        with np.load(p) as z:out[label]=int(z["success"])
    return out

def compare(root,src,target):
    folder=root/"curvature"/src;lock=read(folder/"decision_lock.json");file=folder/("decisions_"+target+".json")
    assert sha(file)==lock[target]["decisions"]
    decision=read(file);source=read(folder/"source_goals.json")
    enrolled={r["id"]:r for r in read(root/"native/protocol.json")["rows"] if r["split"]=="test"}
    totals=np.array(list(source.values())).sum(0)
    static=max(("carry","early","late"),key=lambda k:totals[{"early":0,"late":1,"carry":2}[k]])
    if target!="option":
        primary={r["id"]:r["goals"] for r in read(root/"foundation/summary.json")["rows"]}
        older={r["id"]:r["goals"] for r in read(root/"transfer/summary.json")["results"][target]["rows"]}
    rows=[]
    for rid,r in enrolled.items():
        if target=="option":labels=option_labels(root,rid)
        else:
            phys=primary[rid];keys=("act_carry","act_early_retry","act_late_retry") if target=="act" else ("carry10","early_retry10","late_retry10")
            labels={k:phys[arm] for k,arm in zip(("carry","early","late"),keys)}
            labels["global_signed"]=older[rid][src+"_signed"];labels["global_direct"]=older[rid][src+"_direct"]
        choices={k:decision[rid][k]["choice"] for k in KINDS}
        goals={**labels,**{k:labels[v] for k,v in choices.items()},"source_constant":labels[static],
               "hindsight":max(labels[k] for k in ("carry","early","late"))}
        rows.append(dict(id=rid,task=r["task_name"],heldout=r["meta"]["heldout"],mode=r["mode"],choices=choices,goals=goals))
    panels={}
    for name,subset in (("all",rows),("enrolled",[r for r in rows if not r["heldout"]]),("withheld",[r for r in rows if r["heldout"]])):
        goals={k:sum(r["goals"][k] for r in subset) for k in subset[0]["goals"]}
        contrasts={}
        for a in ("energy","context_turn"):
            for b in ("context_direct","global_signed","global_direct","source_constant","carry"):
                contrasts[a+"_vs_"+b]=paired([r["goals"][a] for r in subset],[r["goals"][b] for r in subset],[r["task"] for r in subset])
        panels[name]=dict(n=len(subset),goals=goals,comparisons=contrasts,requests={k:sum(r["choices"][k]!="carry" for r in subset) for k in KINDS})
    return dict(panels=panels,rows=rows,static=static,decisions=sha(file))

def main(root,stage):
    folder=root/"curvature"
    pairs=[("option","option")] if stage=="option" else [(s,t) for s in ("act","pi") for t in ("act","pi")]
    out={s+"_to_"+t:compare(root,s,t) for s,t in pairs}
    (folder/(stage+"_summary.json")).write_text(json.dumps(out,indent=2)+"\n")
    print({k:v["panels"]["all"]["goals"] for k,v in out.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("stage",choices=["option","reference"])
    a=p.parse_args();main(a.root,a.stage)
