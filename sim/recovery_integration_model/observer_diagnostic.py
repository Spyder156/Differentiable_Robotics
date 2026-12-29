"""Measure how corrective motor fitting changes observed vectors and their four-tick turns."""
import json
from pathlib import Path
import sys

import numpy as np

from actuator_study import HERE
from drive import json_file
from prepare import digest


PROTOCOL={"question":"On the same actual RGB-derived features, measured state, applied commands, instruction and corrected pending plan, how much do nine sequential 192-coordinate emissions change when the trained observer is substituted for its original checkpoint? Compare latest position, four-control displacement, and outgoing-minus-incoming normalized-tangent change in the original shared initialization's coordinates. Camera and planes are unchanged; no outcome is read. An orthogonal change of basis could preserve information while changing this diagnostic.",
 "enrollment":"All available early plus late opportunities on the 60 calibration/45 fresh test records; treat a near-zero pair (1e-7) as undefined for that quantity and retain its count. Summarize conditionally on the observed tasks, with a task-cluster bootstrap for mean cosine. Compare source and fresh rows separately. This is secondary representation characterization, not additional task-efficacy testing."}


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-7)


def measures(z):
    past=z[:,-5]-z[:,0];future=z[:,-1]-z[:,-5]
    return {"latest":z[:,-1],"outgoing_displacement":future,"signed_turn":unit(future)-unit(past)}


def summary(split):
    proto=json.loads((HERE/"protocol.json").read_text())
    entries=[r for r in proto["rows"]if r["split"]==split];rows=[];original=[];corrected=[];sha={}
    for row in entries:
        path=HERE/split/"sensor"/(row["id"]+".npz");sha[row["id"]]=digest(path)
        with np.load(path)as f:
            keep=f["available"].astype(bool)
            original.append(f["transfer_emission"][keep].astype("d"));corrected.append(f["emission"][keep].astype("d"))
            rows.extend([row["task_name"]]*int(keep.sum()))
    tasks=np.array(rows);a=measures(np.concatenate(original));b=measures(np.concatenate(corrected));out={}
    for key in a:
        x=a[key];y=b[key];nx=np.linalg.norm(x,axis=-1);ny=np.linalg.norm(y,axis=-1);valid=(nx>1e-7)&(ny>1e-7)
        xv=x[valid];yv=y[valid];t=tasks[valid]
        if len(xv)==0:
            out[key]={"defined":0,"unavailable":len(x)};continue
        cosine=np.sum(unit(xv)*unit(yv),axis=1);relative=np.linalg.norm(xv-yv,axis=1)/nx[valid]
        means=np.asarray([cosine[t==name].mean()for name in sorted(set(t))])
        ix=np.random.default_rng(512).integers(0,len(means),(20000,len(means)))
        out[key]=dict(defined=int(valid.sum()),undefined=int((~valid).sum()),median_cosine=float(np.median(cosine)),
             mean_cosine=float(cosine.mean()),mean_per_task=float(means.mean()),task_bootstrap95=np.quantile(means[ix].mean(1),[.025,.975]).tolist(),
             median_relative_change=float(np.median(relative)))
    return dict(cases=len(entries),opportunities=len(tasks),measures=out,inputs=sha)


if __name__=="__main__":
    spec=HERE/"observer_protocol.json"
    if sys.argv[1]=="register":
        if spec.exists():assert json.loads(spec.read_text())==PROTOCOL
        else:
            assert not (HERE/"test/sensor").exists()
            json_file(spec,PROTOCOL)
    else:
        assert json.loads(spec.read_text())==PROTOCOL
        result={split:summary(split)for split in ("calibration","test")}
        json_file(HERE/"observer_diagnostic.json",dict(protocol=digest(spec),splits=result))
