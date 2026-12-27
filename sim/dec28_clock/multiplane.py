"""Effect of the orientation bottleneck on paired real outcomes, with an equal-size direct reader."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TurnReader(nn.Module):
    def __init__(self,nx,nc):
        super().__init__()
        self.ctx=nn.Linear(nc,16);self.visual=nn.Linear(nx,32)
        self.mixer=nn.GRU(48,32,batch_first=True)
        self.projection=nn.Linear(32,16,bias=False)
        self.readout=nn.Linear(16,8)
        self.bias=nn.Parameter(torch.zeros(()))

    def forward(self,x,c,kind,return_vector=False):
        goal=self.ctx(c).tanh()
        inputs=torch.cat([self.visual(x).tanh(),goal[:,None].expand(-1,x.size(1),-1)],-1)
        z=self.projection(self.mixer(inputs)[0][:,-3:])
        if kind=='direct':
            pair=z[:,-1].tanh().reshape(-1,8,2)
            features=pair.mean(-1)
        else:
            u,v=F.normalize(z[:,1:]-z[:,:-1],dim=-1,eps=1.e-5).reshape(-1,2,8,2).unbind(1)
            if kind=='oriented':features=u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
            elif kind=='dot':features=(u*v).sum(-1)
            else:raise ValueError(kind)
        weights=self.readout(goal).tanh()
        score=(4*(weights*features).sum(-1)+self.bias).tanh()
        return (score,features) if return_vector else score


def main(root):
    rows=[]
    for p in sorted((root/'features').glob('*.npz')):
        with np.load(p) as f:r={k:f[k] for k in f.files}
        for k in ('part','key','task'):r[k]=str(r[k])
        rows.append(r)
    assert len(rows)==112
    y=np.stack([r['success'] for r in rows]).astype(float)
    part=np.array([r['part'] for r in rows]);eligible=np.array([r['eligible'] for r in rows],bool)
    train=(part=='train')&eligible;test=part=='test';task=np.array([r['task'] for r in rows]);items=np.arange(len(rows))
    c=torch.tensor(np.stack([np.r_[r['language'],r['plan'].flatten()] for r in rows]),dtype=torch.float32)
    c=(c-c[train].mean(0))/c[train].std(0).clamp_min(.05)
    target=torch.tensor(y[:,1]-y[:,0],dtype=torch.float32)
    record={};choices={};seed_results={}
    for feat in ('dino','prediction','straight'):
        xx=[]
        for r in rows:
            a=np.concatenate((r[feat],r['q'],r['controls']),axis=1)
            xx.append(np.pad(a,((8-len(a),0),(0,0)),mode='edge'))
        x=torch.tensor(np.stack(xx),dtype=torch.float32)
        x=(x-x[train].mean((0,1)))/x[train].std((0,1)).clamp_min(.05)
        for kind in ('direct','oriented','dot'):
            key=feat+'_'+kind;scores=[];ranks=[]
            for seed in (11,22,33):
                torch.manual_seed(seed);net=TurnReader(x.shape[-1],c.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
                for _ in range(150):
                    out=net(x[train],c[train],kind);loss=F.smooth_l1_loss(out,target[train])
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                with torch.no_grad():
                    pred,v=net(x,c,kind,True);scores.append(pred.numpy())
                    eig=torch.linalg.eigvalsh(torch.cov(v[test].T)).clamp_min(0)
                    ranks.append(float(eig.sum().square()/eig.square().sum().clamp_min(1e-12)))
            avg=np.mean(scores,0)
            choices[key]=avg>np.median(avg[train]);take=choices[key]
            record[key]=dict(success=int(y[items,take.astype(int)][test].sum()),n=int(test.sum()),early=int(take[test].sum()),
                            mean_effective_signature_rank=float(np.mean(ranks)),parameters=sum(p.numel() for p in net.parameters()))
            seed_results[key]=np.round(scores,6).tolist()
    contrasts={}
    for feat in ('dino','prediction','straight'):
        for b in ('direct','dot'):
            a=choices[feat+'_oriented'];bb=choices[feat+'_'+b]
            diff=y[items,a.astype(int)]-y[items,bb.astype(int)]
            group=np.array([diff[test&(task==t)].mean() for t in np.unique(task[test])])
            idx=np.random.default_rng(3771).integers(len(group),size=(16000,len(group)))
            contrasts[feat+'_oriented_minus_'+b]=dict(mean=float(group.mean()),interval=np.quantile(group[idx].mean(1),[.025,.975]).tolist())
    tmp=root/'multiplane.part';tmp.write_text(json.dumps(dict(results=record,contrasts=contrasts,score=seed_results),allow_nan=False,indent=2));tmp.replace(root/'multiplane.json')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);torch.set_num_threads(1);main(ap.parse_args().root)
