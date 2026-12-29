"""Compare local action credit and whole-trajectory credit on identical physical trees."""
import json
from pathlib import Path
import sys

import numpy as np

from third_recovery_score import contrast,read,save,sha
from timing_tree_score import BRANCHES


def run(study):
    root=study/"encoder_ablation/recovery_timing"
    records=read(root/"case_records.json")
    model=study/"encoder_ablation/sensor_readout/timing_independent"
    lock=read(model/"decision_lock.json")
    p=model/"decisions.json"
    assert lock["decisions_sha256"]==sha(p)
    new={v["id"]:v for v in read(p)["rows"]};assert len(new)==len(records)==54
    tasks=np.array([v["task_name"] for v in records])
    held=np.array([v["heldout"] for v in records])
    out={}
    for head in ("angle_true","direct_true"):
        actual=[];local=[];branches=[]
        for row in records:
            old=row["choices"][head];r=new[row["id"]]
            assert set(r["choices"])>={head}
            branch=r["choices"][head]
            assert branch==("early_retry" if r["early_utilities"][head]>0 else "late_retry" if r["late_utilities"][head]>0 else "carry")
            actual.append(row["outcomes"][old]);local.append(row["outcomes"][branch]);branches.append(branch)
        actual=np.array(actual);local=np.array(local);branches=np.array(branches)
        for tag,mask in (("all",np.ones(len(records),bool)),("heldout",held),("represented",~held)):
            c=contrast(actual[mask],local[mask],tasks[mask])
            out[head+"/"+tag]=dict(joint_vs_independent=c,independent_calls={k:int(np.sum(mask&(branches==k))) for k in BRANCHES})
    result=dict(rows=54,signed_predictions=sha(p),decision_lock=sha(model/"decision_lock.json"),groups=out)
    save(root/"credit_contrast.json",result)
    print(json.dumps({k:v["joint_vs_independent"] for k,v in out.items() if k.endswith("/all")},indent=2))


if __name__=="__main__":run(Path(sys.argv[1]))

