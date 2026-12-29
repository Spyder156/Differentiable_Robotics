"""Prepare labeled source support and isolated sensor-only new cases."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(p):return json.loads(p.read_text())


def source(base):
    root=base/"sensor_readout";dest=root/"third";dest.mkdir(exist_ok=True)
    rows=read(root/"rows.json")[:60]
    ex=[]
    for i,r in enumerate(rows):
        j=[j for j,s in enumerate(rows)if s["task"]==r["task"] and s["mode"]==r["mode"] and s["initial"]!=r["initial"]]
        assert len(j)==1;ex.append(j[0])
    images=np.concatenate([np.load(f)for f in sorted((root/"features").glob("*.npy"))])
    with np.load(root/"inputs.npz")as d:
        order=d["lookup"][:60]
        np.savez_compressed(dest/"source.npz",exterior=images[order[:,0]],wrist=images[order[:,1]],
                            fingers=d["jaw"][:60],language=d["language"][:60],y=d["cal_y"],exchange=ex,
                            ids=[r["id"]for r in rows])


def fresh(base):
    parent=base/"recovery_third";root=base/"sensor_readout";dest=root/"third"
    dest.mkdir(exist_ok=True)
    assert (parent/"prefix_verified.json").is_file()
    cases=[json.loads(line)for line in (parent/"cases.jsonl").read_text().splitlines()]
    known=read(root/"rows.json")
    with np.load(root/"inputs.npz") as f:text={r["instruction"]:t for r,t in zip(known,f["language"],strict=True)}
    seen={};images=[];order=[];jaw=[];language=[];names=[]
    for r in cases:
        key=r["id"]
        with np.load(parent/"exposed"/(key+".npz")) as z:
            assert set(z.files)==set(("rgb","wrist","q","prev","ticks","instruction","id","decision"))
            assert str(z["id"])==key and np.array_equal(z["ticks"],np.arange(int(z["decision"])-19,int(z["decision"])+1))
            jaw.append(z["q"][:,-2:]);language.append(text[str(z["instruction"])]);names.append(key)
            local=[]
            for which in ("rgb","wrist"):
                indices=[]
                for img in z[which]:
                    k=hashlib.sha256(img.tobytes()).digest()
                    if k not in seen:seen[k]=len(images);images.append(img.copy())
                    indices.append(seen[k])
                local.append(indices)
            order.append(local)
    assert len(cases)==45
    np.savez_compressed(dest/"fresh_inputs.npz",lookup=order,fingers=jaw,language=language,ids=names)
    batches=dest/"batches";batches.mkdir(exist_ok=True)
    for i in range(0,len(images),64):np.savez_compressed(batches/f"{i//64:04d}.npz",rgb=np.stack(images[i:i+64]))


def join(base):
    dest=base/"sensor_readout/third"
    x=np.concatenate([np.load(f)for f in sorted((dest/"features").glob("*.npy"))])
    with np.load(dest/"fresh_inputs.npz")as d:
        order=d["lookup"];assert order.shape==(45,2,20) and order.max()==len(x)-1
        np.savez_compressed(dest/"new.npz",exterior=x[order[:,0]],wrist=x[order[:,1]],
                            fingers=d["fingers"],language=d["language"],ids=d["ids"])


if __name__=="__main__":
    {"source":source,"fresh":fresh,"join":join}[sys.argv[2]](Path(sys.argv[1]))
