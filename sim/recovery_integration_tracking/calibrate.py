"""Calibrate the actor's displacement estimates against actual native motion, without goal labels."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from feedback import predictors, sample_path

root=Path(os.environ["RECOVERY_INTEGRATION"])
sys.path.insert(0,str(root/"actor"))
from native import read_actor


def mm(a, b):
    return float(1000*np.mean(np.linalg.norm(a-b,axis=-1)))


@torch.inference_mode()
def main(work):
    raw=np.load(work/"source_windows.npz")
    actor=read_actor(root/"bidi_11.pt")
    paths=[]
    for memory in np.array_split(raw["memory"],max(1,len(raw["memory"])//32)):
        x=torch.as_tensor(memory,device="cuda",dtype=torch.float32)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=actor.plan(x)[1].float()
        xyz=(pred*actor.qs)[...,:3].cpu().numpy()
        paths.append(xyz-xyz[:,:1])
    path=np.concatenate(paths)
    train=raw["layout"]==14
    valid=raw["layout"]==32
    Y=raw["observed"]
    fits=[]
    for phase in np.linspace(.5,1,11):
        p=sample_path(path,phase)
        scale=float(np.clip((p[train]*Y[train]).sum()/max((p[train]**2).sum(),1e-9),0,2))
        fits.append((mm(scale*p[train],Y[train]),float(phase),scale))
    _,phase,scale=min(fits)
    X=predictors(raw["plan"], raw["v0"])
    A=X[train].reshape(-1,9)
    Q=Y[train].reshape(-1,3)
    beta=np.linalg.solve(A.T@A + np.eye(9)*1e-5,A.T@Q)
    p=scale*sample_path(path,phase)
    scores={}
    for name,mask in [("fit",train),("held_layout",valid)]:
        scores[name]=dict(windows=int(mask.sum()),tasks=len(set(raw["task"][mask].tolist())),
                          static_error_mm=mm(0,Y[mask]),issued_pose_error_mm=mm(p[mask],Y[mask]),
                          command_model_error_mm=mm((X@beta)[mask],Y[mask]),
                          raw_same_slot_error_mm=mm(sample_path(path,1.)[mask],Y[mask]))
    out=dict(phase=phase,scale=scale,beta=beta.tolist(),metrics=scores,fit_grid=fits)
    (work/"calibration.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(scores))


if __name__=="__main__":
    main(Path(sys.argv[1]))
