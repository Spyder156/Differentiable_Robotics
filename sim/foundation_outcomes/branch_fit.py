"""Train geometric and free timing heads from two real pi0.5 terminal returns."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Readout(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.enc=nn.Sequential(nn.Linear(271,48),nn.LayerNorm(48),nn.Tanh())
        self.mix=nn.GRU(48,40,batch_first=True)
        self.state=nn.Sequential(nn.Linear(40,32),nn.LayerNorm(32),nn.Tanh())
        self.register_buffer('mean',torch.zeros(271));self.register_buffer('sd',torch.ones(271))
    def forward(self,x):
        h=self.state(self.mix(self.enc(((x-self.mean)/self.sd).clamp(-7,7)))[0])
        if self.mode=='free':return 4*h[:,-1,0]
        scores=[]
        for lag in (2,4):
            d=h[:,lag:]-h[:,:-lag];c=1-F.cosine_similarity(d[:,lag:],d[:,:-lag],dim=-1,eps=1.e-5)
            scores.append(c[:,-4:].mean(1))
        return 4*(torch.stack(scores).mean(0)-.8)


def data(root,proto,split):
    rows=[]
    for item in proto['pairs']:
        if item['split']!=split:continue
        with np.load(root/'pairs'/(item['key']+'.npz')) as z:
            reached=bool(str(z['digest']))
            x=z['obs'];x=np.r_[np.repeat(x[:1],max(0,16-len(x)),axis=0),x][-16:]
            rows.append(dict(**item,x=x,reached=reached,utility=z['utility'],steps=z['steps'],success=z['success'].astype(int)))
    return rows


def train(root):
    out=root/'heads';out.mkdir(exist_ok=True)
    proto=json.loads((root/'protocol.json').read_text());device='cuda' if torch.cuda.is_available() else 'cpu'
    tr=[r for r in data(root,proto,'train') if r['reached']];val=[r for r in data(root,proto,'calibration') if r['reached']]
    X=lambda rows:torch.as_tensor(np.stack([r['x'] for r in rows]),device=device)
    x=X(tr);xv=X(val);locks={}
    for target in ('success','utility'):
        y=np.stack([r[target] for r in tr]);delta=torch.as_tensor(y[:,0]-y[:,1],device=device,dtype=torch.float32)
        cv=np.stack([r[target] for r in val])
        # Decisions tied under this objective supply no relative preference.
        weight=delta.abs();weight=weight/(weight.mean().clamp_min(.001))
        for mode in ('geometry','free'):
            scores=[];weights=[]
            for seed in (11,22,33):
                torch.manual_seed(seed);m=Readout(mode).to(device);m.mean.copy_(x.mean((0,1)));m.sd.copy_(x.std((0,1)).clamp_min(.003))
                opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.006)
                for _ in range(120):
                    logit=m(x)
                    loss=(F.binary_cross_entropy_with_logits(logit,(delta>0).float(),reduction='none')*weight).mean()+.008*logit.square().mean()
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                with torch.no_grad():scores.append(m(xv).cpu().numpy())
                weights.append({k:v.detach().cpu() for k,v in m.state_dict().items()})
            scores=np.stack(scores).mean(0)
            candidates=np.r_[scores.min()-1,np.unique(scores),scores.max()+1]
            def merit(threshold):
                early=scores>threshold
                return float(np.where(early,cv[:,0],cv[:,1]).sum()),-abs(float(early.mean())-.5),-abs(float(threshold))
            threshold=float(max(candidates,key=merit));name=f'{mode}_{target}.pt';path=out/name
            torch.save(dict(mode=mode,weights=weights,threshold=threshold),path)
            locks[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'lock.json').write_text(json.dumps(dict(heads=locks,train=len(tr),calibration=len(val),
        protocol=hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest(),
        native_target='utility'),indent=2))


def models(root,target='utility',device='cuda'):
    out=root/'heads';locks=json.loads((out/'lock.json').read_text())['heads'];result={}
    for mode in ('geometry','free'):
        p=out/f'{mode}_{target}.pt'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=locks[p.name]:raise ValueError('Outcome head changed')
        ck=torch.load(p,map_location=device,weights_only=True);bank=[]
        for w in ck['weights']:
            m=Readout(mode).to(device).eval();m.load_state_dict(w);bank.append((m,ck['threshold']))
        result[mode]=bank
    return result


@torch.inference_mode()
def evaluate(root):
    proto=json.loads((root/'protocol.json').read_text());dev='cuda' if torch.cuda.is_available() else 'cpu';doc={}
    for split in ('train','calibration','gate_heldout','motor_known_long'):
        rows=data(root,proto,split);x=torch.as_tensor(np.stack([r['x'] for r in rows]),device=dev)
        won=np.stack([r['success'] for r in rows]);steps=np.stack([r['steps'] for r in rows]);u=np.stack([r['utility'] for r in rows])
        ids=np.arange(len(rows));modes={};decisions={}
        for target in ('success','utility'):
            for mode,bank in models(root,target,dev).items():
                v=torch.stack([m(x)-c for m,c in bank]).mean(0)
                j=(v<=0).int().cpu().numpy();name=mode+'_'+target
                decisions[name]=j.tolist()
                modes[name]=dict(success=int(won[ids,j].sum()),steps=int(steps[ids,j].sum()),utility=float(u[ids,j].mean()))
        for name,j in [('early',np.zeros(len(rows),int)),('late',np.ones(len(rows),int)),('oracle',u.argmax(1))]:
            modes[name]=dict(success=int(won[ids,j].sum()),steps=int(steps[ids,j].sum()),utility=float(u[ids,j].mean()))
        doc[split]=dict(n=len(rows),reached=sum(r['reached'] for r in rows),early_only=int((won[:,0]>won[:,1]).sum()),
                        late_only=int((won[:,1]>won[:,0]).sum()),arms=modes,keys=[r['key'] for r in rows],decisions=decisions)
    (root/'heads/paired.json').write_text(json.dumps(doc,indent=2));print({k:v['n'] for k,v in doc.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('stage',choices=['fit','evaluate'])
    a=p.parse_args();(train if a.stage=='fit' else evaluate)(a.root)
