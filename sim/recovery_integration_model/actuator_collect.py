"""Execute the same frozen corrected ACT for all branches in a registered independent cohort."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import live
from collect_features import one
from stream import save,finish


def main(root,split,width):
    spec=json.loads((root/"protocol.json").read_text())
    ck=root/"corrected.pt"
    assert live.model_sha(ck)==spec["corrected_actor"]
    cam=live.Camera(live.ROOT/"inputs",Path(os.environ["INERTIA_V1C"]))
    net=live.read_actor(ck);live.vector.camera=cam
    prior_path=root.parent/"inputs/bidi_11.pt"
    assert live.model_sha(prior_path)=="905bae2f3a8bf62706eab9888fa560740e8f76049d5879a15205f16101b8f1a0"
    prior=live.read_actor(prior_path)
    before=torch.backends.mha.get_fastpath_enabled()
    def record(_,d):
        uid=str(d["id"]);policy=str(d["policy"]);folder=split
        if policy=="fixed":
            # Match the archived gate's feature arithmetic, then restore native motor kernels.
            try:
                torch.backends.mha.set_fastpath_enabled(False)
                s=one(net,cam.language[int(d["task_index"])],d)
                legacy=one(prior,cam.language[int(d["task_index"])],d)
                assert np.array_equal(legacy["queue"],s["queue"]) and np.array_equal(legacy["available"],s["available"])
                s["transfer_emission"]=legacy["emission"]
            finally:torch.backends.mha.set_fastpath_enabled(before)
            save(f"{folder}/sensor/{uid}.npz",dict(**s,id=uid,initial=d["initial"]))
        # Retain actual footage and per-tick fingerprints in an independently sealed output.
        keys=("id","policy","initial","task_name","instruction","success","steps","early","late","fork","trigger",
              "frames","rgb","wrist","q","a","physics","q_hash","front_hash","wrist_hash","launch","proposal","opportunities")
        save(f"{folder}/sealed/{uid}_{policy}.npz",{k:d[k]for k in keys})
    live.save=record
    done=set((root/"completed_names.txt").read_text().splitlines())
    rows=[r for r in spec["rows"]if r["split"]==split]
    work=[(r,policy)for r in rows for policy in spec["actions"]if f"{split}/sealed/{r['id']}_{policy}.npz"not in done]
    try:
        if work:
            live.vector(work,width,lambda item:live.live_episode(item[0],net,None,cam,item[1],"corrected_11",spec["corrected_actor"],None))
    finally:finish()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("split",choices=("calibration","test"));p.add_argument("width",type=int)
    a=p.parse_args();main(a.root,a.split,a.width)
