"""Measure when an actually executed learned motor departs from the delivered corrective action."""
import argparse
import json
from pathlib import Path
import numpy as np
from reacquisition import audit as acquisition

def compare(teacher,student,stage):
    f=int(teacher["fork"]);assert f==int(student['fork']) and f==int(teacher[stage])
    if f<0:return dict(eligible=False)
    keys=("physics","q_hash","front_hash","wrist_hash");pre={k:int((teacher[k][:f+1]!=student[k][:f+1]).sum())for k in keys}
    a=teacher["a"][f:];b=student["a"][f:];q=teacher["q"][f:];p=student["q"][f:];n=min(len(a),len(b))
    diff=np.abs(a[:n,:6]-b[:n,:6]);jaw=(a[:n,6]>0)!=(b[:n,6]>0);delta=np.sqrt(((q[:n,:3]-p[:n,:3])**2).sum(1))*1000
    groups={}
    for lo,hi in ((0,8),(8,32),(32,64),(64,128)):
        if n<=lo:continue
        stop=min(n,hi)
        groups[str(lo)]=dict(available=stop-lo,arm_mae=float(diff[lo:stop].mean()),jaw_disagree=float(jaw[lo:stop].mean()),
                             hand_mm=float(delta[lo:stop].mean()),hand_final_mm=float(delta[stop-1]))
    sd=acquisition(student,f);td=acquisition(teacher,f)
    return dict(eligible=True,paired_observations=n,pre=pre,
        teacher_goal=bool(teacher['success']),student_goal=bool(student['success']),teacher_reacquired25=td['second_lift25'] is not None,
        student_reacquired25=sd['second_lift25'] is not None,window=groups,
        first_gripper_difference=int(np.flatnonzero(jaw)[0]) if jaw.any() else None)

def analyze(root):
    rows=json.loads((root/"intent/protocol.json").read_text())["target"];result=[]
    for rid in rows:
        for stage in ("early","late"):
            teach=root/"test/sealed"/f"{rid}_{stage}_retry.npz"
            for name,p in (("neutral",root/"test/sealed"/f"{rid}_{stage}_refresh.npz"),("active",root/"intent/test"/(stage+"_active")/(rid+".npz"))):
                with np.load(teach)as a,np.load(p)as b:result.append(dict(id=rid,stage=stage,intention=name,**compare(a,b,stage)))
    summary={}
    for name in ("neutral","active"):
        group=[r for r in result if r["eligible"] and r["intention"]==name]
        summary[name]={}
        for lo in map(str,(0,8,32,64)):
            vals=[r['window'][lo]for r in group if lo in r['window']]
            summary[name][lo]=dict(paired_records=len(vals),**{k:float(np.median([v[k]for v in vals]))for k in ("arm_mae","jaw_disagree","hand_mm","hand_final_mm")})
    dest=root/"intent/motor_drift.json";dest.write_text(json.dumps(dict(summary=summary,rows=result),indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);analyze(p.parse_args().root)
