"""Match the upstream CVAE objective and learn renewal from a zero-latent action comparison."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from network import PairedACT, K, W, choices
from data import dump,sha

class Bank:
    def __init__(self,root):
        self.info=json.loads((root/'data.json').read_text());self.rows={};self.ids={}
        for r in self.info['rows']:
            with np.load(root/'data'/f"ep{r['id']}.npz") as d:self.rows[r['id']]=(d['rgb'],d['q'],d['a'],r['task'])
            self.ids.setdefault(r['split'],[]).append(r['id'])

    def batch(self,rng,size,split,device):
        samples=[];draw=[]
        for _ in range(size):
            eid=int(rng.choice(self.ids[split]));rgb,q,a,g=self.rows[eid];n=len(a)
            last=0;remaining=5;eligible=[]
            for i in range(1,60):
                op,wait=choices(i,i-last,remaining)
                if op and wait and i-last<n:eligible.append((i,i-last,np.log(op/wait)))
                if op and rng.random()<op/(op+wait):last=i;remaining-=1
            phase,age,p=eligible[rng.integers(len(eligible))]
            now=int(rng.integers(age,n));old=now-age;t=np.array([old,now])
            obs=(t[:,None]+np.arange(-8,1)).clip(0,n-1);target=t[:,None]+np.arange(K)
            samples.append((rgb[obs],q[obs],a[target.clip(0,n-1)],target>=n,g,age,p))
            draw.append([eid,old,now,phase])
        return [torch.as_tensor(np.stack(v),device=device) for v in zip(*samples)],np.array(draw,dtype='<i4')


def objective(m,x):
    rgb,q,a,pad,task,age,prior=x;b=len(q);goal=F.one_hot(task,num_classes=W).float()
    q=(q-m.qm)/m.qs;y=(a-m.am)/m.astd
    frames=rgb.flatten(0,1) if m.mode!='stock' else rgb[:,:,-1:].flatten(0,1)
    v=m.camera_features(frames);g=goal.repeat_interleave(2,0)
    path=m.path_emissions(v,q.flatten(0,1),g) if m.mode!='stock' else None
    batch=m.batch(v[:,-1],q[:,:,-1].flatten(0,1),g,path[:,-1] if path is not None else None,y.flatten(0,1),pad.flatten(0,1))
    loss,report=m.stock(batch)
    if m.mode!='turn':return loss,report
    # Direct motor targets condition the training-time VAE only. Produce real zero-latent
    # forecasts without those targets before computing a detached local timing utility.
    m.stock.model.eval()
    with torch.no_grad():
        pred=m.predict({k:v for k,v in batch.items() if k not in ('action','action_is_pad')})[0].reshape(b,2,K,7)
        off=torch.arange(5,device=age.device)[None];idx=age[:,None]+off
        valid=(idx<K)&~pad[:,1,:5]
        held=pred[:,0].gather(1,idx.clamp_max(K-1)[...,None].expand(-1,-1,7))
        err=lambda cand: ((cand-y[:,1,:5]).abs().mean(-1)*valid).sum(1)/valid.sum(1)
        advantage=err(held)-err(pred[:,1,:5])
    m.stock.model.train()
    logit=m.score(path.reshape(b,2,3,W)[:,1],held[:,0],age)
    timing=-((logit+prior.float()).sigmoid()*advantage).mean()
    report.update(clock_loss=float(timing.detach()),imitation_advantage=float(advantage.mean()))
    return loss+timing,report

@torch.inference_mode()
def validate(m,bank,device):
    rng=np.random.default_rng(42111);count=0;arm=0.;jaw=0;m.eval()
    for _ in range(16):
        x,_=bank.batch(rng,8,'validation',device);im,q,a,pad,task,_,_=x
        q=(q[:,1]-m.qm)/m.qs;g=F.one_hot(task,num_classes=W).float()
        v=m.camera_features(im[:,1] if m.mode!='stock' else im[:,1,-1:])
        z=m.path_emissions(v,q,g) if m.mode!='stock' else None
        y=m.predict(m.batch(v[:,-1],q[:,-1],g,z[:,-1] if z is not None else None))[0]*m.astd+m.am
        ok=~pad[:,1];arm+=float(((y[...,:6]-a[:,1,:,:6]).abs().mean(-1)*ok).sum())
        jaw+=int((((y[...,6]>0)!=(a[:,1,:,6]>0))*ok).sum());count+=int(ok.sum())
    m.train();return dict(arm_mae=arm/count,gripper_wrong=jaw/count,valid_controls=count)

def state_hash(d):
    h=hashlib.sha256()
    for k,v in sorted(d.items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def fit(root,mode,seed,steps,batch,save,match_seconds=0.):
    bank=Bank(root);device='cuda';torch.set_num_threads(1);torch.manual_seed(seed)
    m=PairedACT(mode,device).to(device)
    for k,x,y in [('rgb','im_mean','im_std'),('a','am','astd'),('q','qm','qs')]:
        mean,std=bank.info['stats'][k];getattr(m,x).copy_(torch.tensor(mean));getattr(m,y).copy_(torch.tensor(std))
    common=state_hash({k:v for k,v in m.state_dict().items() if k.startswith(('stock.','vision.'))})
    opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.0001)
    params=sum(p.numel() for p in m.parameters())
    stockparams=sum(p.numel() for p in m.stock.parameters())+sum(p.numel() for p in m.vision.parameters())
    rng=np.random.default_rng(17231+seed);draw=bytes(32);out=root/'models';out.mkdir(exist_ok=True)
    m.train();gpu_ms=0.;train_wall=0.;validation_wall=0.;since=time.monotonic()
    start=0
    cursor=root/'cursors'/f'{mode}_{seed}.pt';cursor.parent.mkdir(exist_ok=True)
    if cursor.exists():
        c=torch.load(cursor,map_location='cpu',weights_only=False)
        m.load_state_dict(c['model']);opt.load_state_dict(c['opt'])
        start=c['step'];rng.bit_generator.state=c['rng'];torch.set_rng_state(c['torch']);torch.cuda.set_rng_state(c['cuda'])
        draw=c['draw'];gpu_ms=c['gpu_ms'];train_wall=c['train_wall'];validation_wall=c['validation_wall'];grads=c['grads']
    for step in range(start+1,steps+1):
        t=time.monotonic();x,ids=bank.batch(rng,batch,'train',device);draw=hashlib.sha256(draw+ids.tobytes()).digest()
        begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record()
        opt.zero_grad(set_to_none=True);loss,r=objective(m,x);loss.backward()
        if step==1:
            grads={k:sum(float(p.grad.detach().square().sum()) for p in block.parameters() if p.grad is not None)**.5 for k,block in [('backbone',m.vision),('latent_posterior',m.stock.model.vae_encoder),('action',m.stock.model.action_head),('mixer',m.temporal),('turn',m.reference)]}
            assert all(grads[k]>0 for k in ('backbone','latent_posterior','action'))
            if mode=='turn':assert grads['mixer']>0 and grads['turn']>0
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();end.record();end.synchronize()
        gpu_ms+=begin.elapsed_time(end);train_wall+=time.monotonic()-t
        if step==1 or step%50==0:print(mode,step,r,f'{gpu_ms/1000:.1f} GPU seconds',flush=True)
        stop=(root/'stop_new_work').exists() or (match_seconds>0 and step%250==0 and gpu_ms/1000>=match_seconds)
        if step in save or step==steps or stop:
            vt=time.monotonic();valid=validate(m,bank,device);validation_wall+=time.monotonic()-vt
            p=out/f'{mode}_{seed}_{step}.pt';tmp=p.with_suffix('.part')
            torch.save(dict(state={k:v.cpu() for k,v in m.state_dict().items()},mode=mode,seed=seed,step=step,goals=bank.info['goals']),tmp);tmp.replace(p)
            dump(p.with_suffix('.json'),dict(sha256=sha(p),mode=mode,seed=seed,step=step,training_examples=step*batch*2,training_minibatch_digest=draw.hex(),
                common_init=common,source=sha(root/'data.json'),validation=valid,first_gradient=grads,upstream_parameters=stockparams,total_parameters=params,
                training_gpu_seconds=gpu_ms/1000,training_wall_seconds=train_wall,validation_seconds=validation_wall,elapsed=time.monotonic()-since))
            temp=cursor.with_suffix('.part')
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),step=step,rng=rng.bit_generator.state,torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),draw=draw,gpu_ms=gpu_ms,train_wall=train_wall,validation_wall=validation_wall,grads=grads),temp);temp.replace(cursor)
            if stop:break
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=('stock','mixed','turn'));p.add_argument('--seed',type=int,default=11)
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--batch',type=int,default=8);p.add_argument('--save',nargs='*',type=int,default=[400,1200])
    p.add_argument('--match-seconds',type=float,default=0.)
    fit(**vars(p.parse_args()))
