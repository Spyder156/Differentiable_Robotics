"""Source-only pretraining for scene and motion prediction on prepared task-conditioned states."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from model import PredictiveToken


def main(cache,root):
    root.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((cache/'manifest.json').read_text())
    eps=[]
    m=np.zeros(271);sq=np.zeros(271);count=0
    for row in manifest['splits']['train']:
        with np.load(cache/'episodes'/row['file']) as r:
            z,q,a=r['z'],r['q'],r['a'];prev=np.r_[np.zeros_like(a[:1]),a[:-1]]
            if len(a)<26:continue
            x=np.c_[z,q,prev].astype(np.float64)
            m+=x.sum(0);sq+=(x*x).sum(0);count+=len(x)
            eps.append((z,q,prev,a))
    if len(eps)!=1183:raise ValueError(f'Unexpected source cohort {len(eps)}')
    m/=count;std=np.sqrt(np.maximum(sq/count-m*m,1.e-7))
    torch.manual_seed(251225);rng=np.random.default_rng(251225)
    model=PredictiveToken().cuda();model.mean.copy_(torch.tensor(m));model.std.copy_(torch.tensor(std).clamp_min(.002))
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.003)
    losses=[]
    for step in range(900):
        batch=[]
        for ep in rng.integers(len(eps),size=72):
            z,q,prev,a=eps[ep];t=rng.integers(15,len(a)-10)
            batch.append([z[t-15:t+11],q[t-15:t+11],prev[t-15:t+11],a[t:t+10]])
        args=[torch.as_tensor(np.stack(v),device='cuda',dtype=torch.float32) for v in zip(*batch)]
        loss=model.auxiliary(*args);opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%50==0 or step==899:
            losses.append([step+1,float(loss)]);print(losses[-1],flush=True)
    path=root/'pretrained.pt';torch.save(model.state_dict(),path)
    (root/'pretrain.json').write_text(json.dumps(dict(episodes=len(eps),frames=count,losses=losses,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),manifest=hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('root',type=Path)
    a=p.parse_args();main(a.cache,a.root)
