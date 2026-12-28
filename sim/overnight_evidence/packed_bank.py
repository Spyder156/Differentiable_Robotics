"""Immutable local-worker read cache for repeatedly analyzing the same frozen observation banks."""
import fcntl,hashlib,json,os,pickle,tempfile
from pathlib import Path
import numpy as np
import torch
from bank import Bank as OriginalBank,R


def Bank(split, device, subset=None):
    if subset is not None or not (R/"features.complete").exists() or not (R/"loss_labels.complete").exists():
        return OriginalBank(split,device,subset)
    digest=hashlib.sha256()
    for p in (R/"manifest.jsonl",R/"protocol.json",R/"code/bank.py",R/"code/losslabels.py",R/"code/features.py"):
        digest.update(p.read_bytes())
    cache=Path(tempfile.gettempdir())/("overnight_evidence_bank_"+digest.hexdigest()[:24])/split
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (cache/"build.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not (cache/"ready").exists():
            b=OriginalBank(split,"cpu")
            required=json.loads((R/"protocol.json").read_text())["counts"][split]
            assert b.N==required
            metadata={k:v for k,v in b.__dict__.items() if k not in ("device","data")}
            with (cache/"metadata.pickle").open("wb") as handle:pickle.dump(metadata,handle,protocol=5)
            index={}
            for k,v in b.data.items():
                p=cache/(k+".npy");arr=v.numpy();np.save(p,arr,allow_pickle=False)
                loaded=np.load(p,mmap_mode="r",allow_pickle=False);assert loaded.dtype==arr.dtype and np.array_equal(loaded,arr)
                index[k]=dict(dtype=arr.dtype.str,shape=arr.shape)
            (cache/"index.json").write_text(json.dumps(index))
            (cache/"ready").write_text(digest.hexdigest())
            del b
    # This private, per-job metadata is generated exclusively by the checked code above.
    b=OriginalBank.__new__(OriginalBank)
    with (cache/"metadata.pickle").open("rb") as handle:b.__dict__.update(pickle.load(handle))
    b.device=device;b.data={}
    for k,spec in json.loads((cache/"index.json").read_text()).items():
        mem=np.load(cache/(k+".npy"),mmap_mode="c",allow_pickle=False)
        assert mem.dtype.str==spec["dtype"] and list(mem.shape)==spec["shape"]
        b.data[k]=torch.as_tensor(mem,device=device)
    return b

if __name__=="__main__":
    for split in ("train","newlayout","newtask","validation"):
        b=Bank(split,"cpu");print(split,b.N,b.T,flush=True)
