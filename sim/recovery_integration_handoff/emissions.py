"""Compute the exit clock's nine causal states from the option's observed history."""
import io
import sys
import tarfile
from pathlib import Path
import numpy as np
import torch

ROOT=Path("/tmp/aktok_recovery_integration")
sys.path[:0]=[str(ROOT/"actor"),str(ROOT/"gates"),"/tmp/aktok_recovery_integration_model/code"]
from native import Camera,read_actor
from collect_features import one

def main():
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    actor=read_actor(ROOT/"bidi_11.pt")
    with np.load(ROOT/"inputs/text_clip.npz") as z:
        language=(z["tokens"]*z["mask"][...,None]).sum(1)/z["mask"].sum(1)[:,None]
    words=torch.tensor(language,device="cuda",dtype=torch.float32);table={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|") as tar:
        for item in tar:
            if not item.isfile():continue
            with np.load(io.BytesIO(tar.extractfile(item).read())) as f:
                data={k:f[k] for k in ("z","prev","q","launch","proposal","ticks")}
                onset=int(f["fork"])
                data.update(early=onset+15 if onset>=0 else -1,late=onset+55 if onset>=0 else -1)
                values=one(actor,words[int(f["task_index"])],data);rid=str(f["id"])
            if any(values["available"]):
                for k,av in enumerate(values["available"]):
                    if av:assert values["age"][k,-1]==10
            for k,v in dict(values,ids=rid).items():table.setdefault(k,[]).append(v)
    assert len(table["ids"]) in (45,60)
    buf=io.BytesIO();np.savez_compressed(buf,**{k:np.stack(v) for k,v in table.items()})
    sys.stdout.buffer.write(buf.getvalue())

if __name__=="__main__":main()
