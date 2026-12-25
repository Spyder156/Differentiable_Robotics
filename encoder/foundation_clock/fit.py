"""Dense value-of-refresh supervision behind a fixed turn operator or a scalar gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.enc=nn.Sequential(nn.Linear(256+23,56),nn.LayerNorm(56),nn.Tanh())
        self.rnn=nn.GRU(56,48,batch_first=True)
        self.proj=nn.Sequential(nn.Linear(48,32),nn.LayerNorm(32),nn.Tanh())
        self.register_buffer('mean',torch.zeros(279));self.register_buffer('std',torch.ones(279))

    def features(self,z,q,prev):
        dq=torch.diff(q,dim=1,prepend=q[:,:1])
        return torch.cat([z,q,dq,prev],-1)

    def scores(self,z,q,prev):
        x=((self.features(z,q,prev)-self.mean)/self.std).clamp(-7,7)
        h=self.proj(self.rnn(self.enc(x))[0])
        if self.mode=='free':return 4*h[...,0]
        tt=torch.arange(h.shape[1],device=h.device);scores=[]
        for lag in (2,4):
            u=h[:,(tt-lag).clamp_min(0)]-h[:,(tt-2*lag).clamp_min(0)]
            v=h-h[:,(tt-lag).clamp_min(0)]
            product=u.norm(dim=-1)*v.norm(dim=-1)
            scores.append(((product-(u*v).sum(-1))/(2*product+1.e-5)).clamp(0,1))
        return 8*(torch.stack(scores).mean(0)-.45)

    def logits(self,z,q,prev):
        age=torch.arange(6,10,device=z.device)
        return self.scores(z,q,prev)[:,15+age]+.55*(age-8)


def probabilities(logit):
    h=F.pad(logit.sigmoid(),(0,1),value=1)
    survival=F.pad(1-h[:,:-1],(1,0),value=1).cumprod(1)
    return h*survival


def choice(logits):
    hit=F.pad(logits>=0,(0,1),value=True)
    return hit.int().argmax(1)


def load_data(root,proto,split,device):
    selected=[r for r in proto['windows'] if r['split']==split]
    rows=[]
    for row in selected:
        name=row['name']
        with np.load(root/'windows'/(name+'.npz')) as z, np.load(root/'costs'/(name+'.npz')) as c:
            rows.append([z['z'],z['q'],z['prev'],c['cost']])
    return tuple(torch.as_tensor(np.stack(col),device=device,dtype=torch.float32) for col in zip(*rows)),selected


def calibrate(net,val):
    with torch.no_grad():log=net.logits(*val[:3])
    idx=torch.arange(len(log),device=log.device)
    settings=[]
    for cut in (-1.,-.5,0.,.5,1.):
        sel=choice(log-cut)
        settings.append((float(val[3][idx,sel].mean()),abs(float(sel.float().mean())-2),abs(cut),cut))
    return min(settings)


def summaries(nets,data,rows):
    z,q,a,cost=data
    with torch.no_grad():
        real=[];prefix=[]
        for net,threshold in nets:
            out=net.logits(z,q,a)-threshold
            causal=[]
            for d in range(6,10):
                x=net.scores(z[:,:16+d],q[:,:16+d],a[:,:16+d])[:,-1]
                causal.append(x+.55*(d-8)-threshold)
            prefix.append(float((out-torch.stack(causal,1)).abs().max()))
            real.append(out)
        if max(prefix)>1.e-4:raise ValueError('Prefix parity failed')
        sel=choice(torch.stack(real).mean(0)).cpu().numpy()
    c=cost.cpu().numpy();idx=np.arange(len(sel))
    by_task={}
    for tid in sorted({r['task'] for r in rows}):
        mask=np.array([r['task']==tid for r in rows])
        by_task[tid]=float((c[idx,sel]-c[:,2])[mask].mean())
    vals=np.array(list(by_task.values()));draw=np.random.default_rng(251225).choice(vals,(6000,len(vals))).mean(1)
    return dict(n=len(sel),tasks=len(vals),selected=float(c[idx,sel].mean()),fixed8=float(c[:,2].mean()),oracle=float(c.min(1).mean()),
                durations=np.bincount(sel,minlength=5).tolist(),macro_vs_fixed=float(vals.mean()),task_95=np.quantile(draw,[.025,.975]).tolist(),
                max_prefix_discrepancy=max(prefix),choices=sel.tolist(),keys=[r['name'] for r in rows])


def run(root,stage):
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    proto=json.loads((root/'protocol.json').read_text());out=root/'heads';out.mkdir(exist_ok=True)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if stage=='fit':
        train,train_rows=load_data(root,proto,'train',dev);val,val_rows=load_data(root,proto,'calibration',dev)
        z,q,a,c=train;cost=(c-c.min(1,keepdim=True).values)
        scale=float(cost.amax(1).median().clamp_min(.003))
        normalized=cost/scale
        output={}
        for mode in ('geometry','free'):
            for seed in (11,22,33):
                torch.manual_seed(seed)
                model=Head(mode).to(dev);x=model.features(z,q,a)
                model.mean.copy_(x.mean((0,1)));model.std.copy_(x.std((0,1)).clamp_min(.002))
                opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.003)
                path=out/f'{mode}_{seed}.pt';best=None
                for step in range(1,301):
                    idx=torch.randint(len(z),(48,),device=dev);log=model.logits(z[idx],q[idx],a[idx]);prob=probabilities(log)
                    target=(-normalized[idx]/.45).softmax(1)
                    loss=(prob*normalized[idx]).sum(1).mean()-.15*(target*prob.clamp_min(1e-8).log()).sum(1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                    if step in (50,150,300):
                        score=calibrate(model,val)
                        if best is None or score<best:
                            best=score;torch.save(dict(mode=mode,weights=model.state_dict(),threshold=score[-1],step=step),path)
                output[path.name]=dict(sha256=sha(path),calibration_cost=best[0])
        (out/'lock.json').write_text(json.dumps(dict(heads=output,protocol=sha(root/'protocol.json'),fit=sha(Path(__file__)),
                  source_windows=len(train_rows),cal_windows=len(val_rows),deploy='Mean calibrated logits over seeds 11,22,33'),indent=2))
        return
    lock=json.loads((out/'lock.json').read_text())
    test,rows=load_data(root,proto,'test',dev)
    result={}
    for mode in ('geometry','free'):
        ensemble=[]
        for seed in (11,22,33):
            p=out/f'{mode}_{seed}.pt'
            if sha(p)!=lock['heads'][p.name]['sha256']:raise ValueError('Head checkpoint differs')
            ck=torch.load(p,map_location=dev,weights_only=True);m=Head(mode).to(dev).eval();m.load_state_dict(ck['weights'])
            ensemble.append((m,ck['threshold']))
        result[mode]=summaries(ensemble,test,rows)
    (out/'test.json').write_text(json.dumps(result,indent=2))
    print({k:(v['n'],v['selected'],v['fixed8'],v['oracle']) for k,v in result.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('stage',choices=['fit','evaluate'])
    args=p.parse_args();run(args.root,args.stage)
