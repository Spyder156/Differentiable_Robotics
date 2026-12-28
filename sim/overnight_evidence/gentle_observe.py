"""Frozen recognizers on genuinely observed dual-camera prefixes, using no new model fitting."""
import collections
import hashlib
import json
import fcntl
import time

import numpy as np
import torch

from features import clean
from gentle_physics import G, put, sha
from observer import text_code
from recovery_reader import Reader, R, MODES


def verify_weights():
    primary=R/"recovery/decision_lock.json"
    hashes=json.loads(primary.read_text())["models"]
    files=[R/"models"/f"{k}_s{s}.pt" for k in MODES for s in (11,22,33)]
    for p in files:assert sha(p)==hashes[p.name],p.name
    return dict(primary_gate_lock_sha256=sha(primary),checkpoints_sha256={p.name:hashes[p.name] for p in files},models=list(MODES),source_fits=3)

def main():
    job=(G/"observer_process.lock").open("a")
    fcntl.flock(job.fileno(),fcntl.LOCK_EX)
    assert (G/"selection.json").is_file()
    receipt=G/"observer_lock.json"
    assert json.loads(receipt.read_text())==verify_weights()
    if (G/"frozen_observers.json").exists():
        cached=json.loads((G/"frozen_observers.json").read_text())
        assert len(cached["outputs"])==588
        return
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    reader=Reader()
    manifest=[json.loads(x) for x in (G/"manifest.jsonl").read_text().splitlines()]
    groups=collections.defaultdict(list)
    for r in manifest:groups[r["group"]].append(r)
    outputs={};cache=G/"observer_parts";cache.mkdir(exist_ok=True)
    weights={k:{str(s):sha(R/"models"/f"{k}_s{s}.pt") for s in (11,22,33)} for k in MODES}
    for ordinal,(group,variants) in enumerate(groups.items()):
        checkpoint=cache/(group+".json")
        if checkpoint.exists():
            outputs.update(json.loads(checkpoint.read_text()));continue
        while not all((G/"data"/r["split"]/(r["id"]+".npz")).is_file() for r in variants):time.sleep(4)
        indexed=[];lookup={};images=[]
        for r in variants:
            with np.load(G/"data"/r["split"]/(r["id"]+".npz")) as f:
                t=f["ticks"];i=np.flatnonzero((t%2==0)&(t<=max(r["decision"],r["retention_tick"])))
                if not len(i):
                    indexed.append((r,None,int(t[-1])));continue
                index=[]
                for view in ("rgb","wrist"):
                    ids=[]
                    for img in f[view][i]:
                        h=hashlib.blake2b(img.tobytes(),digest_size=16).digest()
                        if h not in lookup:lookup[h]=len(images);images.append(img)
                        ids.append(lookup[h])
                    index.append(ids)
                v=reader.words[clean(f["language"])];v=v/(np.linalg.norm(v)+1e-8)
                prev=np.concatenate((f["previous"][None],f["actions"]))
                indexed.append((r,dict(q=f["q"][i],prev=prev[i],ticks=t[i],goal=v,name=text_code(r["target"]),index=np.asarray(index).T),int(t[-1])))
        visual=np.concatenate([reader.camera.encode(images[i:i+48]) for i in range(0,len(images),48)]) if images else None
        part={}
        for r,x,end in indexed:
            out={}
            if x is not None:x["z"]=visual[x.pop("index")]
            for name,t in (("decision",r["decision"]),("retention",r["retention_tick"])):
                if x is not None and end>=t and x["ticks"][0]<=t:
                    out[name]=reader.predict(x,r["close"],t)
            part[r["id"]]=out
        put(checkpoint,part);outputs.update(part)
        if ordinal%10==0:print(ordinal+1,len(groups),len(images),flush=True)
    assert set(outputs)=={r["id"] for r in manifest}
    put(G/"frozen_observers.json",dict(checkpoints_sha256=weights,models=list(MODES),seed_aggregation="Mean probability across the same trained seeds 11/22/33.",
                   outputs=outputs,features="Actual previous action and measured q; deterministic every-second-native-frame dual-camera DINO. Each right edge uses existing observations only. Scores are [historical stable acquisition,current bilateral grasp,current elevated hold,loss after hold,revisited earlier closure's eventual acquisition estimate]."))
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["lock"]:
        assert not (G/"selection.json").exists()
        doc=verify_weights()
        if (G/"observer_lock.json").exists():assert json.loads((G/"observer_lock.json").read_text())==doc
        else:put(G/"observer_lock.json",doc)
    else:main()
