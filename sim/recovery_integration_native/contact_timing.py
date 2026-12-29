"""Locate the measured hand, actual named-object acquisition and external disturbance in native time."""
import argparse
import json
from pathlib import Path
import numpy as np

def first(mask):
    hits=np.flatnonzero(mask);return int(hits[0]) if len(hits) else None

def audit(root,split):
    protocol=json.loads((root/"protocol.json").read_text());rows=[]
    for case in protocol["rows"]:
        if case["split"]!=split:continue
        path=root/split/("branches"if split=="source"else"sealed")/(case["id"]+"_carry.npz")
        if not path.exists():continue
        with np.load(path)as f:
            q=f["q"];a=f["a"];idx=int(f["truth_target"]);touch=f["truth_touch"][:,idx].any(-1)
            grasp=f["truth_grasp"][:,idx];rise=f["truth_rise"][:,idx];ph=case["phases"]
            early=int(f["early"]);late=int(f["late"]);mode=case["mode"]
            closure=first((a[:,6]>0)&(np.r_[-1,a[:-1,6]]<0))
            friction=np.zeros(len(touch),bool);force=np.zeros(len(touch),bool)
            if mode=="slick":friction[max(0,ph["close"]-1):ph["decision"]+3]=True
            if mode=="slip":
                friction[ph["grasp"]+3:ph["decision"]+3]=True;force[ph["grasp"]+3:ph["grasp"]+8]=True
            rows.append(dict(id=case["id"],group=case["task_name"],layout=case["init"],mode=mode,
                trigger=str(f["trigger"]),early=early,late=late,source_close=ph["close"],source_grasp=ph["grasp"],
                hand_first_close=closure,target_first_touch=first(touch),target_first_bilateral=first(grasp),
                target_first_held25=first(grasp&(rise>.025)),ever_touch=bool(touch.any()),true_held25=bool((grasp&(rise>.025)).any()),
                contact_during_friction=bool((friction&touch).any()),grasp_during_pulse=bool((force&grasp).any()),
                contact_during_pulse=bool((force&touch).any()),
                friction_ticks=int(friction.sum()),pulse_ticks=int(force.sum()),
                early_jaw_mm=(float(np.abs(q[early,6:8]).sum()*1000)if early>=0 else None),
                late_jaw_mm=(float(np.abs(q[late,6:8]).sum()*1000)if late>=0 else None)))
    summary={}
    for mode in ("nominal","offset_near","offset_far","slick","slip"):
        sub=[r for r in rows if r["mode"]==mode]
        summary[mode]=dict(total=len(sub),**{k:sum(r[k]for r in sub)for k in ("ever_touch","true_held25","contact_during_friction","contact_during_pulse","grasp_during_pulse")})
    return dict(split=split,rows=rows,summary=summary)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("split",choices=["source","test"])
    a=p.parse_args();d=audit(a.root,a.split);o=a.root/(a.split+"_timing_audit.json")
    o.write_text(json.dumps(d,indent=2)+"\n");print(json.dumps(d["summary"],indent=2))
