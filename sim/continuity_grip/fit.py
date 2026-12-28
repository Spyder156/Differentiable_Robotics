"""Match ordinary future-state classification to a gripper first-transition objective."""
import io
import hashlib
import json
import struct
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from grip_head import GripReader, switch_prob, HISTORY, LOOK

def read_split():
    n=struct.unpack('!Q',sys.stdin.buffer.read(8))[0]
    data=sys.stdin.buffer.read(n)
    assert len(data)==n
    with np.load(io.BytesIO(data)) as d:
        return {k:d[k] for k in d}, hashlib.sha256(data).hexdigest()

def prepare(d):
    offsets=np.r_[0,np.cumsum(d['length'])]
    start=np.repeat(offsets[:-1],d['length']);end=np.repeat(offsets[1:],d['length'])
    x=torch.from_numpy(d['x'].astype('float32'))
    t=np.arange(len(x));y=d['target'].astype('int64')
    events=np.flatnonzero((y!=np.roll(y,1))&(t!=start))
    near=np.unique(np.clip(events[:,None]+np.arange(-4,5),start[events,None],end[events,None]-1))
    hist=np.maximum(t[:,None]+np.arange(1-HISTORY,1),start[:,None])
    future=t[:,None]+np.arange(LOOK)
    valid=future<end[:,None]
    return x,torch.from_numpy(hist),torch.from_numpy(y[np.minimum(future,end[:,None]-1)]),torch.from_numpy(valid),near

def loss(logit,y,valid,kind):
    if kind=='state':
        v=F.cross_entropy(logit,y,reduction='none')
        return (v*valid).sum()/valid.sum()
    mode=torch.arange(2)[None,:,None]
    hit=(y[:,None,:]!=mode)
    prior_hits=F.pad(hit.long().cumsum(-1)[:,:,:-1],(1,0))
    risk=valid[:,None,:]&(prior_hits==0)
    v=F.binary_cross_entropy_with_logits(logit,hit.float(),reduction='none')
    return (v*risk).sum()/risk.sum()

def count_hits(a,b):
    i=j=hits=0
    while i<len(a) and j<len(b):
        if a[i]<b[j]-2:i+=1
        elif b[j]<a[i]-2:j+=1
        else:i+=1;j+=1;hits+=1
    return hits

def calibrate(scores,data):
    rates=[.2,.35,.5,.65,.8]
    grid=np.array([(a,b) for a in rates for b in rates])
    ngrid=len(grid);offset=0;by_task={}
    for task,n in zip(data['task'],data['length']):
        rate=scores[offset:offset+n];y=data['target'][offset:offset+n];offset+=n
        pred=np.zeros((n,ngrid),bool);prev=np.zeros(ngrid,'int64');idx=np.arange(ngrid)
        for i,v in enumerate(rate):
            now=prev^(v[prev]>grid[idx,prev]);pred[i]=now;prev=now.astype('int64')
        out=by_task.setdefault(int(task),np.zeros((ngrid,10),int))
        old=np.r_[False,y[:-1]];actual=y!=old;changes=pred!=np.vstack([np.zeros((1,ngrid),bool),pred[:-1]])
        out[:,0]+=(pred&y[:,None]).sum(0);out[:,1]+=(~pred&~y[:,None]).sum(0);out[:,2]+=y.sum();out[:,3]+=(~y).sum()
        for mode in (0,1):
            gt=np.flatnonzero(actual&(y==mode))
            for j in range(ngrid):
                got=np.flatnonzero(changes[:,j]&(pred[:,j]==mode))
                slot=4+mode*3
                out[j,slot:slot+3]+=(count_hits(got,gt),len(got),len(gt))
    values=[]
    for v in by_task.values():
        bal=(v[:,0]/v[:,2].clip(1)+v[:,1]/v[:,3].clip(1))/2
        f1=.5*(2*v[:,4]/(v[:,5]+v[:,6]).clip(1)+2*v[:,7]/(v[:,8]+v[:,9]).clip(1))
        values.append(np.stack([bal,f1],axis=1))
    equal=np.mean(values,axis=0);idx=int(equal.mean(1).argmax())
    return dict(criterion=float(equal[idx].mean()),balanced_accuracy=float(equal[idx,0]),macro_directional_f1=float(equal[idx,1]),threshold=grid[idx].tolist())

def run(dest):
    torch.set_num_threads(2);dest.mkdir(exist_ok=True)
    a,fa=read_split();v,fv=read_split()
    x,hist,y,valid,near=prepare(a)
    vx,vh,*_=prepare(v)
    mu=x.mean(0);sd=x.std(0).clamp_min(.02);x=((x-mu)/sd).clamp(-8,8);vx=((vx-mu)/sd).clamp(-8,8)
    assert len(a['episode'])==1183 and len(v['episode'])==131 and not(set(a['episode'])&set(v['episode']))
    report=dict(source=fa,validation=fv,episodes=[1183,131],controls=[len(x),len(vx)],runs={})
    for kind in ['state','event']:
        torch.manual_seed(11);net=GripReader()
        rng=np.random.default_rng(7923);optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        best=-1;history=[]
        for step in range(1,1401):
            indices=np.r_[rng.integers(len(x),size=32),rng.choice(near,32)]
            pred=net(x[hist[indices]]);cost=loss(pred,y[indices],valid[indices],kind)
            optim.zero_grad();cost.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optim.step()
            if step not in (400,900,1400):continue
            with torch.inference_mode():
                score=torch.cat([switch_prob(net(vx[h]),kind) for h in vh.split(256)]).numpy()
            c=calibrate(score,v);c['step']=step;history.append(c)
            print(kind,c,flush=True)
            if c['criterion']>best:
                best=c['criterion'];selected=c
                torch.save(dict(state=net.state_dict(),kind=kind,mu=mu,sd=sd,threshold=c['threshold'],step=step),dest/(kind+'.pt'))
        report['runs'][kind]=dict(selected=selected,history=history,sha256=hashlib.sha256((dest/(kind+'.pt')).read_bytes()).hexdigest())
    (dest/'fit.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':run(Path(sys.argv[1]))
