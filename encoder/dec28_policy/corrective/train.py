"""Distill a frozen ACT's genuine fresh-command predictions on historical sensor states."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from control import ROOT,SOURCE,Feedback,parent,native,sha,save_json

def lang(path):
    with np.load(path) as f:return torch.tensor((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None],device='cuda',dtype=torch.float32)

@torch.inference_mode()
def requery(root,base,seed):
    reg=json.loads((root/'data/registration.json').read_text());text=lang(root/'data/text_clip.npz')
    arrays={k:[] for k in ('cells','q','plan','future','begin','validation')};off=0
    for p in sorted((SOURCE/str(seed)).glob('*.npz')):
        if sha(p)!=reg['source'][f'reward/source/{seed}/{p.name}']:raise ValueError('Source identity')
        with np.load(p) as f:
            raw=torch.from_numpy(f['raw']).float().cuda();q=torch.from_numpy(f['q']).cuda();act=torch.from_numpy(f['applied']).cuda()
            prev=torch.cat([torch.zeros_like(act[:1]),act[:-1]]);goal=text[int(f['lang'])][None];n=len(q);valid=int(f['init'])==32
        cells=base.image(raw).half().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            code=base.actor.observe(cells[None],q[None],prev[None],goal)[0]
            idx=(torch.arange(n,device='cuda')[:,None]+torch.arange(-5,1,device='cuda')).clamp_min(0)
            cmds=[];states=[]
            for i in idx.split(64):
                actions,pose,_=base.actor.plan(code[i])
                cmds.append(actions[:,:10].float()*base.actor.astd+base.actor.am)
                states.append(pose[:,:10].float())
        data=(cells,q,torch.cat(cmds),torch.cat(states),torch.full((n,),off,device='cuda'),torch.full((n,),valid,device='cuda'))
        for k,v in zip(arrays,data):arrays[k].append(v)
        off+=n
    return {k:torch.cat(v).clone() for k,v in arrays.items()}

def prepare(base,net,d):
    with torch.no_grad():
        v=d['cells'][~d['validation']].flatten(1);mean=v.mean(0);cov=(v-mean).T@(v-mean)/(len(v)-1)
        eig,vectors=torch.linalg.eigh(cov);net.vmean.copy_(mean);net.basis.copy_(vectors[:,-32:]);net.vstd.copy_(eig[-32:].sqrt().clamp_min(.001))
        projected=net.project(d['cells']);q=(d['q']-base.actor.qm)/base.actor.qs
        t,age=torch.where(torch.arange(len(q),device='cuda')[:,None]-d['begin'][:,None]>=torch.arange(1,10,device='cuda'))
        age=age+1;o=t-age;stale=d['plan'][o,age]
        elapsed=(native(d['plan']).cumsum(1)[o,age-1]/age[:,None])
        expected=q[o]+d['future'][o,age]
        ctx=net.common(projected[o],q[o],expected,native(stale),elapsed,age)
        return dict(ctx=ctx,v=projected[t],q=q[t],eq=expected,stale=stale,target=native(d['plan'][t,0]),val=d['validation'][t])
def measure(out,target,scale):
    e=(out[:,:6].clamp(-1,1)-target[:,:6]).abs()/scale[:6]
    grip=((out[:,6]>0)!=(target[:,6]>0)).float()
    return torch.stack([e.mean(),grip.mean(),e.mean()+grip.mean()])
def fit(seed):
    torch.manual_seed(seed);torch.set_float32_matmul_precision('highest')
    root=ROOT;base=parent(root,seed);raw=requery(root,base,seed)
    forecast=Feedback().cuda();x=prepare(base,forecast,raw);del raw
    train=torch.where(~x['val'])[0];val=torch.where(x['val'])[0];scale=base.actor.astd.clamp_min(.03)
    rng=torch.Generator(device='cuda').manual_seed(seed+101);op=torch.optim.AdamW(forecast.predict.parameters(),lr=.00065)
    best=float('inf');saved=None;predlog={}
    for step in range(1,1501):
        i=train[torch.randint(len(train),(512,),generator=rng,device='cuda')]
        delta=forecast.forecast(x['ctx'][i])-x['v'][i];loss=F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.2)
        op.zero_grad();loss.backward();op.step()
        if step%250==0:
            with torch.no_grad():err=float((forecast.forecast(x['ctx'][val])-x['v'][val]).abs().mean())
            predlog[step]=err
            if err<best:best=err;saved={k:v.detach().clone() for k,v in forecast.state_dict().items()}
    forecast.load_state_dict(saved)
    with torch.no_grad():expv=torch.cat([forecast.forecast(a) for a in x['ctx'].split(2048)])
    receipt=dict(seed=seed,parent=sha(root/'models'/f'joint_{seed}.pt'),registration=sha(root/'data/registration.json'),
        train_origins=72,validation_origins=24,train_windows=len(train),validation_windows=len(val),
        forecast_validation=predlog,static_view_mae=float((x['ctx'][val,:32]-x['v'][val]).abs().mean()),
        pose_mae=float((x['eq'][val]-x['q'][val]).abs().mean()),source_code={n:sha(Path(__file__).with_name(n)) for n in ('train.py','control.py')})
    for mode in ('innovation','direct'):
        torch.manual_seed(seed+1001);net=Feedback().cuda();net.load_state_dict(forecast.state_dict())
        # Both heads start with the identical correction function; only feedback coordinates vary.
        op=torch.optim.AdamW(net.correct.parameters(),lr=.0006);rng.manual_seed(seed+161)
        def pred(i,kind):
            delta=net(x['ctx'][i],expv[i],x['eq'][i],x['v'][i],x['q'][i],kind)
            return x['stale'][i]+delta*scale
        best=float('inf');track={};f=root/'models'/f'{mode}_{seed}.pt'
        for step in range(1,2501):
            i=train[torch.randint(len(train),(512,),generator=rng,device='cuda')];out=pred(i,mode);y=x['target'][i]
            arm=F.smooth_l1_loss(out[:,:6].clamp(-1,1)/scale[:6],y[:,:6]/scale[:6],beta=.2)
            grip=F.binary_cross_entropy_with_logits(out[:,6]*4,(y[:,6]>0).float())
            op.zero_grad();(arm+.25*grip).backward();torch.nn.utils.clip_grad_norm_(net.correct.parameters(),2.);op.step()
            if step%250==0:
                with torch.no_grad():v=measure(pred(val,mode),x['target'][val],scale).tolist()
                track[step]=v
                if v[-1]<best:
                    best=v[-1];winner=step;tmp=f.with_suffix('.part');torch.save(net.state_dict(),tmp);tmp.replace(f)
        net.load_state_dict(torch.load(f,weights_only=True))
        with torch.no_grad():
            stats={k:measure(a,x['target'][val],scale).tolist() for k,a in [('open',x['stale'][val]),(mode,pred(val,mode)),('zero',pred(val,'zero'))]}
        save_json(f.with_suffix('.json'),dict(**receipt,method=mode,weight=sha(f),chosen=winner,trajectory=track,heldout_by_initialization=stats))
        print(seed,mode,winner,stats,flush=True)

if __name__=='__main__':
    for s in (11,22):fit(s)
