"""Small zero-write stereo residual anchored to all ten released pi05 controls."""
import hashlib,json,io
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from foundation_data import OUT

class Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.regions=nn.Sequential(nn.Conv2d(3,24,5,3),nn.SiLU(),nn.Conv2d(24,40,3,2),nn.SiLU(),
                                   nn.Conv2d(40,48,3,2),nn.SiLU(),nn.AdaptiveAvgPool2d(2))
        self.compress=nn.Sequential(nn.Linear(2*4*48+15,96),nn.LayerNorm(96),nn.SiLU())
        self.mix=nn.GRU(96,96,batch_first=True)
        self.combine=nn.Sequential(nn.Linear(96+70,160),nn.LayerNorm(160),nn.SiLU())
        self.write=nn.Linear(160,70);nn.init.zeros_(self.write.weight);nn.init.zeros_(self.write.bias)
        self.change=nn.Linear(160,39)
        self.register_buffer('rm',torch.zeros(15));self.register_buffer('rs',torch.ones(15))
    def forward(self,rgb,robot,plan):
        b=len(plan);x=rgb.permute(0,1,2,5,3,4).reshape(-1,3,64,64).float()/127.5-1
        region=self.regions(x).reshape(b,3,-1);q=((robot-self.rm)/self.rs).clamp(-6,6)
        state,_=self.mix(self.compress(torch.cat([region,q[:,None].expand(-1,3,-1)],-1)))
        h=self.combine(torch.cat([state[:,-1],plan.flatten(1)],-1))
        residual=.3*self.write(h).reshape(b,10,7).tanh()
        return residual,self.change(h)
def load(split):
    data=[]
    for p in sorted((OUT/'calibration').glob(split+'_*.npz')):
        with np.load(p) as z:data.append([z[k] for k in ('rgb','robot','plan','actions','next_change')])
    return [torch.from_numpy(np.concatenate(col)).cuda() for col in zip(*data)]
def cost(plan,target):
    return dict(arm=float((plan[...,:6]-target[...,:6]).abs().mean()),jaw=float(((plan[...,6]>0)!=(target[...,6]>0)).float().mean()))
def main():
    dev=load('train');val=load('validation'); _,q,_,_,obs=dev
    out=OUT/'fit';out.mkdir(exist_ok=True)
    for seed in (11,22,33):
        for arm in ('action','sensory'):
            torch.manual_seed(seed);m=Anchor().cuda();m.rm.copy_(q.mean(0));m.rs.copy_(q.std(0).clamp_min(.002))
            rng=np.random.default_rng(seed+19431);tx=torch.optim.AdamW(m.parameters(),lr=3e-4)
            for step in range(1600):
                ii=rng.choice(len(q),32); rgb,robot,plan,target,change=[x[ii] for x in dev]
                corr,forecast=m(rgb,robot,plan);prediction=plan+corr
                if step==0:assert torch.equal(plan,prediction)
                act=F.smooth_l1_loss(prediction[...,:6],target[...,:6],beta=.15)+.20*F.smooth_l1_loss(prediction[...,6],target[...,6],beta=.3)
                future=F.smooth_l1_loss(forecast,((change-obs.mean(0))/obs.std(0).clamp_min(.002)).clamp(-6,6))
                loss=act+(.04*future if arm=='sensory' else 0);tx.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);tx.step()
            with torch.no_grad():
                coefficients=(0,.25,.5,1);r,p,a=val[0],val[2],val[3];rs=[]
                for i in range(0,len(r),64):
                    sl=slice(i,i+64);rs.append(m(r[sl],val[1][sl],p[sl])[0])
                delta=torch.cat(rs);stats=[cost(p+s*delta,a) for s in coefficients]
                selected=min(range(4),key=lambda i:stats[i]['arm']+.15*stats[i]['jaw'])
            path=out/f'{arm}_{seed}.pt';torch.save(m.state_dict(),path)
            info=dict(sha=hashlib.sha256(path.read_bytes()).hexdigest(),arm=arm,seed=seed,alpha=coefficients[selected],validation=list(zip(coefficients,stats)),train=len(q),val=len(r))
            path.with_suffix('.json').write_text(json.dumps(info));print(info,flush=True)
    (OUT/'fit.complete').touch()
if __name__=='__main__':main()
