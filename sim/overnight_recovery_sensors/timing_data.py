"""Prepare isolated late observations and aligned complete source return triplets."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(p):return json.loads(p.read_text())


def stage(base):
    dest=base/"sensor_readout/timing";native=base/"recovery_timing";dest.mkdir(exist_ok=True)
    with np.load(base/"sensor_readout/early/order.npz")as f:
        ids=f["ids"];lang=f["language"]
    q=[];order=[];seen={};images=[]
    for key in ids:
        with np.load(native/"exposed"/(str(key)+".npz"))as f:
            assert set(f)=={"id","rgb","wrist","q","ticks","prev","decision","instruction"}
            assert str(f["id"])==key and np.array_equal(f["ticks"],np.arange(int(f["decision"])-19,int(f["decision"])+1))
            with np.load(base/"recovery_early/exposed"/(str(key)+".npz"))as early:
                assert str(f["instruction"])==str(early["instruction"]) and int(f["decision"])>int(early["decision"])
            q.append(f["q"][:,-2:]);pair=[]
            for sensor in ("rgb","wrist"):
                subset=[]
                for img in f[sensor]:
                    digest=hashlib.sha256(img.tobytes()).digest()
                    if digest not in seen:seen[digest]=len(images);images.append(img.copy())
                    subset.append(seen[digest])
                pair.append(subset)
            order.append(pair)
    batches=dest/"batches";batches.mkdir(exist_ok=True)
    for i in range(0,len(images),64):np.savez_compressed(batches/f"{i//64:04d}.npz",rgb=np.stack(images[i:i+64]))
    np.savez_compressed(dest/"late_order.npz",lookup=order,fingers=q,language=lang,ids=ids)


def join(base):
    dest=base/"sensor_readout/timing";native=base/"recovery_timing"
    x=np.concatenate([np.load(f)for f in sorted((dest/"features").glob("*.npy"))])
    with np.load(dest/"late_order.npz")as f:
        ix=f["lookup"];assert ix.shape==(90,2,20) and ix.max()+1==len(x)
        late={k:f[k] for k in ("fingers","language","ids")}
        late.update(exterior=x[ix[:,0]],wrist=x[ix[:,1]])
    for name,sl in (("source",slice(0,36)),("new",slice(36,90))):
        with np.load(base/"sensor_readout/early"/(name+".npz"))as early:
            assert np.array_equal(early["ids"],late["ids"][sl]);out={"ids":early["ids"]}
            for key in ("fingers","language","exterior","wrist"):
                out[key]=np.stack((early[key],late[key][sl]),axis=1)
        if name=="source":
            goals=read(native/"calibration_goals.json");assert set(goals)==set(out["ids"])
            out["returns"]=np.array([[goals[k][branch] for branch in ("early_retry","late_retry","carry")] for k in out["ids"]],dtype="f")
        np.savez_compressed(dest/(name+".npz"),**out)


if __name__=="__main__":{"stage":stage,"join":join}[sys.argv[2]](Path(sys.argv[1]))
