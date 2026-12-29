"""Pack unique observed frames and source-only training inputs into the HDD archive."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


def read(p):
    return json.loads(p.read_text())


def main(base, out):
    out.mkdir(exist_ok=True,parents=True)
    old=read(base/"recovery_credit/rows.json")
    fresh=read(base/"recovery_replication/sensor_rows.json")
    native={r["id"]:r for r in map(json.loads,(base/"recovery_replication/cases.jsonl").read_text().splitlines())}
    rows=old+[dict(id=r["id"],task=native[r["id"]]["task_name"],initial=native[r["id"]]["init"],
                   heldout=native[r["id"]]["heldout"],mode=native[r["id"]]["mode"],instruction=r["instruction"],
                   decision=r["decision"]) for r in fresh]
    assert len(rows)==330 and len(set(r["id"]for r in rows))==330
    archive=base.parent/"evidence/recovery/prefix"
    refs={}; images=[]; lookup=[]; jaw=[]; act=[]; times=[]
    for r in rows:
        key=r["id"]
        prefix=(archive/(key+".npz") if "/"in key else base/"recovery_replication/prefix"/(key+".npz"))
        with np.load(prefix)as f:
            t=int(f["decision"]);ix=np.flatnonzero((t-20<f["ticks"])&(f["ticks"]<=t));assert np.array_equal(f["ticks"][ix],np.arange(t-19,t+1))
            assert str(f["instruction"])==r["instruction"]
            jaw.append(f["q"][ix,-2:]);act.append(f["prev"][ix]);times.append(f["ticks"][ix])
            order=[]
            for view in ("rgb","wrist"):
                ids=[]
                for img in f[view][ix]:
                    h=hashlib.sha256(img.tobytes()).digest()
                    if h not in refs:
                        refs[h]=len(images);images.append(img.copy())
                    ids.append(refs[h])
                order.append(ids)
            lookup.append(order)
    targets=read(base/"recovery_credit/calibration.json")
    assert set(targets)==set(r["id"] for r in rows[:60])
    lookup=np.array(lookup); arrays=dict(lookup=lookup,jaw=jaw,actions=act,ticks=times)
    tasks={re.sub(r"[^a-z0-9 ]","",v.lower()).strip():int(k) for k,v in read(base/"inputs/tasks.json").items()}
    with np.load(base/"inputs/text_clip.npz") as lang:
        pool=(lang["tokens"]*lang["mask"][...,None]).sum(1)/lang["mask"].sum(1)[:,None]
    arrays["language"]=np.stack([pool[tasks[re.sub(r"[^a-z0-9 ]","",r["instruction"].lower()).strip()]] for r in rows]).astype("f")
    arrays["cal_y"]=np.array([targets[r["id"]]["decision"]-targets[r["id"]]["carry"] for r in rows[:60]],"f")
    np.savez_compressed(out/"inputs.npz",**arrays)
    (out/"rows.json").write_text(json.dumps(rows))
    batches=out/"batches";batches.mkdir(exist_ok=True)
    for i in range(0,len(images),64):
        np.savez_compressed(batches/f"{i//64:04d}.npz",rgb=np.stack(images[i:i+64]))
    print(f"{len(rows)} histories, {len(images)} distinct images, {len(list(batches.glob('*.npz')))} packets",flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
