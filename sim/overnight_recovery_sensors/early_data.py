"""Stage only the signed early support and the disjoint blind sensor packet."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(p):return json.loads(p.read_text())


def stage(base):
    native=base/"recovery_early";root=base/"sensor_readout";dest=root/"early"
    dest.mkdir(exist_ok=True)
    roster=[json.loads(line)for line in (native/"cases.jsonl").read_text().splitlines()]
    rows=sorted(roster,key=lambda r:r["split"]!="cal")
    assert len(rows)==90 and [r["split"] for r in rows]==["cal"]*36+["test"]*54
    with np.load(root/"inputs.npz")as d:
        texts={r["instruction"]:v for r,v in zip(read(root/"rows.json"),d["language"],strict=True)}
    lookup=[];images=[];unique={};jaws=[];language=[]
    for r in rows:
        with np.load(native/"exposed"/(r["id"]+".npz"))as f:
            assert set(f)=={"rgb","wrist","q","prev","ticks","instruction","id","decision"}
            assert r["id"]==str(f["id"]) and np.array_equal(f["ticks"],np.arange(int(f["decision"])-19,int(f["decision"])+1))
            jaws.append(f["q"][:,-2:]);language.append(texts[str(f["instruction"])])
            sensors=[]
            for key in ("rgb","wrist"):
                ids=[]
                for frame in f[key]:
                    digest=hashlib.sha256(frame.tobytes()).digest()
                    if digest not in unique:unique[digest]=len(images);images.append(frame.copy())
                    ids.append(unique[digest])
                sensors.append(ids)
            lookup.append(sensors)
    batches=dest/"batches";batches.mkdir(exist_ok=True)
    for i in range(0,len(images),64):np.savez_compressed(batches/f"{i//64:04d}.npz",rgb=np.stack(images[i:i+64]))
    np.savez_compressed(dest/"order.npz",lookup=lookup,fingers=jaws,language=language,ids=[r["id"]for r in rows])


def join(base):
    dest=base/"sensor_readout/early";native=base/"recovery_early"
    x=np.concatenate([np.load(f)for f in sorted((dest/"features").glob("*.npy"))])
    with np.load(dest/"order.npz")as f:
        ix=f["lookup"];assert ix.max()+1==len(x)
        a={k:np.asarray(f[k])for k in ("fingers","language","ids")}
        a.update(exterior=x[ix[:,0]],wrist=x[ix[:,1]])
    src={k:v[:36]for k,v in a.items()};test={k:v[36:]for k,v in a.items()}
    targets=read(native/"calibration_goals.json");assert set(targets)==set(src["ids"])
    src["y"]=np.array([targets[k]["decision"]-targets[k]["carry"]for k in src["ids"]],dtype="f")
    np.savez_compressed(dest/"source.npz",**src)
    np.savez_compressed(dest/"new.npz",**test)


if __name__=="__main__":{"stage":stage,"join":join}[sys.argv[2]](Path(sys.argv[1]))
