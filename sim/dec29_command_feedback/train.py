"""Enumerate legal cut times while the controller consumes its own previous action."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from study import Policy, LOW,HIGH,HISTORY,TOTAL,KINDS,SEEDS
from report import cluster

def dump(p,x):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)

class Data:
    def __init__(self,root):
        with np.load(root/'windows.npz') as f:self.d={k:torch.from_numpy(f[k]).cuda() for k in f.files}
        self.ids=self.d.pop('index').cpu().numpy()
        with np.load('/workspace/aktok/text_clip.npz') as f:
            a=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.lang=torch.from_numpy(a).float().cuda()
        self.tr,self.val,self.test=[np.flatnonzero(self.ids[:,0]==x) for x in range(3)]
    def batch(self,ix):
        return tuple(self.d[k][ix].float() for k in ('z','q','prev'))+(self.lang[self.ids[ix,1]],self.d['actions'][ix].float())

def recurrent(net,b,mode,kind):
    z,q,past,lang,target=b;B=len(z);D=13
    u=(z-net.zm)/net.zs;local=net.visual(u);q=(q-net.qm)/net.qs;words=net.lang(lang)
    vv=torch.cat((local[:,:HISTORY],q[:,:HISTORY],past[:,:HISTORY],words[:,None].expand(-1,HISTORY,-1)),-1)
    _,memory=net.memory(vv)
    memory=memory.repeat_interleave(D,1)
    rows=torch.arange(B,device=z.device)
    branch=torch.arange(D,device=z.device)
    candidates=net.cuts
    output=[];scores=[];prev_turn=[];all_pred=[]
    for t in range(TOTAL):
        i=HISTORY+t
        prior=issued.detach() if t and mode=='self' else past[:,i,None].expand(-1,D,-1)
        sensor=torch.cat([local[:,i,None].expand(-1,D,-1),q[:,i,None].expand(-1,D,-1),prior,words[:,None].expand(-1,D,-1)],-1)
        h,memory=net.memory(sensor.reshape(B*D,1,-1),memory);h=h.reshape(B,D,-1)
        mixed=u[:,i,None]+net.enrich(h)
        at_slow=mixed[:,-1]
        if LOW<=t<HIGH:
            first=prev_turn[-1]-prev_turn[-2]; second=at_slow-prev_turn[-1]
            angular=(F.normalize(second,dim=-1,eps=1e-6)-F.normalize(first,dim=-1,eps=1e-6)).norm(dim=-1)/2
            angular=torch.where((first.norm(dim=-1)>1e-6)&(second.norm(dim=-1)>1e-6),angular,0.)
            rd=net.direct_visual;direct=net.boundary(torch.cat([rd(at_slow),rd(first),rd(second)],-1)).squeeze(-1)
            scores.append(net.logit(angular,direct,kind))
        prev_turn.append(at_slow)
        if t==0:
            plan=net.decode(mixed[:,0]).reshape(B,1,HIGH,7).expand(-1,D,-1,-1)
            start_h=h
        if LOW<=t<=HIGH:
            j=t-LOW
            new=net.decode(mixed[:,j]).reshape(B,1,HIGH,7)
            mask=(branch==j)[None,:,None]
            plan=torch.where(mask[...,None],new,plan)
            start_h=torch.where(mask,h,start_h)
        age=torch.where(candidates<=t,t-candidates,torch.full_like(candidates,t))
        held=plan[:,branch,age]
        pred=held+net.feedback(torch.cat((held,h-start_h),-1));all_pred.append(pred)
        raw=(pred*net.ast+net.am).clamp(-1,1)
        issued=torch.cat([raw[:,:,:6],torch.where(raw[:,:,6:]>=0,1.,-1.)],-1)
    predictions=torch.stack(all_pred,dim=2)
    logits=torch.stack(scores,1);lp=F.logsigmoid(-logits)
    dist=(F.pad(lp.cumsum(1),(1,0))+F.pad(F.logsigmoid(logits),(0,1))).exp()
    choose=(lp.cumsum(1)>np.log(.5)).sum(1)
    if kind=='fixed':
        choose=torch.full_like(choose,12-LOW);dist=F.one_hot(choose,D).to(predictions)
    y=(target-net.am)/net.ast
    bcost=F.smooth_l1_loss(predictions,y[:,None].expand_as(predictions),reduction='none').mean((-1,-2))
    return (dist*bcost).sum(1).mean(),predictions[rows,choose],choose+LOW,y

@torch.no_grad()
def measure(net,ds,idx,mode,kind):
    error=[];cut=[];event=[];total=[]
    for st in range(0,len(idx),16):
        b=ds.batch(idx[st:st+16]);_,pred,c,y=recurrent(net,b,mode,kind)
        error.extend((pred-y).abs().mean((1,2)).tolist());cut.extend(c.tolist())
        sg=(pred*net.ast+net.am)[:,:,6]>=0;truth=b[-1][:,:,6]>=0
        change=truth!=(b[2][:,HISTORY:,6]>=0)
        event.extend(((sg==truth)&change).sum(1).tolist());total.extend(change.sum(1).tolist())
    return np.asarray(error),np.asarray(cut),int(sum(event)),int(sum(total))

def train(root,ds,seed,kind,mode,steps):
    out=root/'models';p=out/f'{mode}_{kind}_{seed}'
    if p.with_suffix('.json').is_file():return
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    w=torch.load(root/f'full_coverage_{seed}.pt',map_location='cuda',weights_only=True)
    net=Policy({k:w[k] for k in ('zm','zs','qm','qs','am','ast')},ds.lang.shape[1]).cuda();net.load_state_dict(w)
    with torch.no_grad():
        angles=[]
        for st in range(0,len(ds.tr),64):
            b=ds.batch(ds.tr[st:st+64]);angles.append(net.observe(*b[:4])[0][:,LOW:HIGH].flatten())
        net.threshold.copy_(torch.quantile(torch.cat(angles),.85))
        # Confirm the explicit teacher-history recurrence against the parallel motor on the same windows.
        b=ds.batch(ds.tr[:8]);score,d,tok,h=net.observe(*b[:4]);_,cut=net.distribution(score,d,kind)
        ref=net.trajectories(tok,h,cut[:,None])[:,0]
        _,actual,chosen,_=recurrent(net,b,'teacher',kind)
        if not torch.equal(cut,chosen) or (ref-actual).abs().max()>.003:raise ValueError(('Teacher path mismatch',kind,(ref-actual).abs().max(),cut,chosen))
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.005)
    best=float('inf');tr=[];tick=time.monotonic()
    for step in range(steps+1):
        if step%100==0 or step==steps:
            err,_,_,_=measure(net,ds,ds.val,'self',kind)
            ids=ds.ids[ds.val,1];v=float(np.mean([err[ids==j].mean() for j in np.unique(ids)]))
            tr.append([step,v])
            if v<best:
                best=v;selected=step;tmp=p.with_suffix('.tmp');torch.save(net.state_dict(),tmp);tmp.replace(p.with_suffix('.pt'))
        if step==steps:break
        ix=rng.choice(ds.tr,16,replace=False);b=ds.batch(ix)
        if mode=='teacher':loss=net(b,kind)[0]
        else:loss=recurrent(net,b,mode,kind)[0]
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    net.load_state_dict(torch.load(p.with_suffix('.pt'),weights_only=True))
    tests={}
    for condition in ('teacher','self'):
        err,cut,hit,n=measure(net,ds,ds.test,condition,kind)
        tests[condition]=dict(error=err.tolist(),cut=cut.tolist(),exact_transition_hits=hit,transitions=n)
    dump(p.with_suffix('.json'),dict(mode=mode,kind=kind,seed=seed,history=tr,selected=selected,test=tests,
        seconds=time.monotonic()-tick))
    print(p.name,selected,tests['self']['exact_transition_hits'],np.mean(tests['self']['error']),flush=True)

def summary(root,ds):
    result={};sources={};tasks=ds.ids[ds.test,1]
    for mode in ('teacher','self'):
        for k in KINDS:
            name=mode+'_'+k;j=[json.loads((root/'models'/f'{name}_{seed}.json').read_text()) for seed in SEEDS]
            y=np.mean([r['test']['self']['error'] for r in j],axis=0)
            sources[name]=y;result[name]=dict(self_error=cluster(y,tasks),teacher_error=cluster(np.mean([r['test']['teacher']['error'] for r in j],0),tasks),
                exact_transition_recall=float(np.mean([r['test']['self']['exact_transition_hits']/r['test']['self']['transitions'] for r in j])))
    compare={k:cluster(sources['self_'+k]-sources['teacher_'+k],tasks) for k in KINDS}
    dump(root/'offline.json',dict(arms=result,training_difference=compare,heldout_windows=len(tasks),seeds=SEEDS))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--steps',type=int,default=400);a=p.parse_args()
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    ds=Data(a.root);(a.root/'models').mkdir(exist_ok=True)
    for seed in SEEDS:
        for k in KINDS:
            for m in ('teacher','self'):train(a.root,ds,seed,k,m,a.steps)
    summary(a.root,ds)
