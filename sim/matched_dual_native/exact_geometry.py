"""Replay only arrived sensor windows and the actual held plan using original GPU arithmetic."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def pack(root, tag, output):
    with tarfile.open(output,"w") as arc:
        for p in sorted((root/"trials"/tag).glob("*_i12.npz")):
            with np.load(p) as f:
                keys=("front","wrist","q","prev","launch","proposal","task_index","utility","weight_sha256")
                buf=io.BytesIO();np.savez_compressed(buf,**{k:f[k] for k in keys});buf.seek(0)
                info=tarfile.TarInfo(p.name);info.size=len(buf.getbuffer());arc.addfile(info,buf)


def replay(root, weight):
    import torch
    from model import ActorPolicy, HISTORY
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    model=ActorPolicy.load(weight).model
    with np.load(root/"inputs/text_clip.npz") as f:
        # Mirror CUDA language storage and conversion in the original camera.
        lang=torch.as_tensor((f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    digest=hashlib.sha256(weight.read_bytes()).hexdigest();rows=[]
    with torch.inference_mode(),tarfile.open(mode="r|",fileobj=sys.stdin.buffer) as archive:
        for member in archive:
            payload=archive.extractfile(member).read()
            with np.load(io.BytesIO(payload)) as f:
                assert str(f["weight_sha256"])==digest
                fields=[f[k]for k in ("front","wrist","q","prev")]
                cuts=f["launch"];proposals=f["proposal"];original=f["utility"];task=int(f["task_index"])
                ticks=np.flatnonzero(np.isfinite(original))
                observed=[];matched=[];geometries=[]
                for t in ticks:
                    idx=np.maximum(0,np.arange(t-HISTORY+1,t+1))
                    arrays=[torch.as_tensor(v[idx],device="cuda")[None] for v in fields]
                    h=model.encode(*arrays,lang[task][None])
                    phase=torch.full((1,1),int(t%20),device="cuda",dtype=torch.long)
                    anchor=torch.full_like(phase,HISTORY-1)
                    held=torch.as_tensor(proposals[np.searchsorted(cuts,t,side="left")-1],device="cuda")[None]
                    score=float(model.logit(h,anchor,phase,held))
                    observed.append(score)
                    matched.append((score>0 or t%20==15)==(t in cuts))
                difference=np.abs(original[ticks]-observed)
                rows.append(dict(id=member.name[:-4],candidates=len(ticks),correct=sum(bool(x)for x in matched),
                                 max_abs=float(difference.max()) if len(ticks) else 0,
                                 observed_sha256=hashlib.sha256(payload).hexdigest(),
                                 max_abs_tick=int(ticks[difference.argmax()]) if len(ticks) else None))
    print(json.dumps(dict(weights=digest,cases=len(rows),candidates=sum(r['candidates']for r in rows),
                          correct=sum(r['correct']for r in rows),max_abs=max(r['max_abs']for r in rows),
                          protocol="Same original GPU and FP32 actor. At each reached phase5..15 intake exactly the last 12 actually arrived front/wrist,q,previous controls, the instruction and the latest genuine proposal launched strictly before that tick. Use source-frozen actor logit verbatim. No outcome, future commands, target position or next image enters. First and mandated final queries follow the real 2/20 constraint.",rows=rows)))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("pack","verify"));p.add_argument("root",type=Path)
    p.add_argument("--tag");p.add_argument("--output",type=Path);p.add_argument("--weight",type=Path);a=p.parse_args()
    if a.command=="pack":pack(a.root,a.tag,a.output)
    else:replay(a.root,a.weight)
