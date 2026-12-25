"""Fit an observation-only state estimator using training-time physical supervision."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import FrameEncoder
from prepare import DATA,protocol
from readouts import words
from state_model import VisualState, WIDTH, affine_scan, initial_zero


def file_hash(path):return sha256(path.read_bytes()).hexdigest()


def raw(row):
    with np.load(DATA/'frozen_feats'/row['file']) as f:
        x=np.concatenate((f['cls'],f['grid'].reshape(len(f['cls']),-1)),axis=1)
        return torch.from_numpy(x),torch.from_numpy(f['state'].astype('float32')),torch.from_numpy(f['actions'].astype('float32'))


class Projector:
    def __init__(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.anchor=FrameEncoder(ck['token_projection']).cuda().eval();self.mean=ck['mean'].cuda();self.axes=ck['axes'].cuda();self.scale=ck['scale'].cuda()

    @torch.inference_mode()
    def __call__(self,x):return ((self.anchor.anchor(x.cuda().float())-self.mean)@self.axes/self.scale).clamp(-9,9)


def fit_projector(study,rows,folder):
    pca=torch.load(study/'pca.pt',map_location='cpu',weights_only=True);anchor=FrameEncoder(pca).cuda().eval();sample=[]
    with torch.inference_mode():
        for r in rows:
            x,_,_=raw(r);tt=np.linspace(0,len(x)-1,8,dtype=int);sample.append(anchor.anchor(x[tt].cuda().float()))
        x=torch.cat(sample);mean=x.mean(0);x=x-mean;torch.manual_seed(37111);_,_,A=torch.pca_lowrank(x,q=WIDTH+12,center=False,niter=4);A=A[:,:WIDTH];sd=(x@A).std(0).clamp_min(1e-4)
        # Partial whitening keeps most semantic coordinate scale while reducing dominant scene axes.
        scale=(sd*sd.mean()).sqrt();torch.save(dict(token_projection=pca,mean=mean.cpu(),axes=A.cpu(),scale=scale.cpu()),folder/'projection.pt')


def native_targets(x,q,a):
    n=len(x);t=torch.arange(n,device=x.device);dt=torch.arange(-5,6,device=x.device);ix=(t[:,None]+dt).clamp(0,n-1);valid=(t[:,None]+dt==ix);jaw=q[:,6]-q[:,7];pos=(q[ix,:3]-q[:,None,:3]).norm(dim=-1);djaw=abs(jaw[ix]-jaw[:,None]);w=valid*torch.exp(-.5*((dt/2.4)**2+(pos/.018)**2+(djaw/.008)**2))*(a[ix,6].sign()==a[:,None,6].sign());target=(w[...,None]*x[ix]).sum(1)/w.sum(1,keepdim=True).clamp_min(.01)
    dq=torch.cat((q[1:]-q[:-1],torch.zeros_like(q[:1])),0);physical=torch.cat((dq[:,:6],(dq[:,6]-dq[:,7])[:,None]),-1)
    return target,physical


def cached(rows,p,study,train):
    items=[]
    for r in rows:
        x,q,a=raw(r);x=p(x);q=q.cuda();a=a.cuda();target,physical=native_targets(x,q,a)
        e=dict(x=x,teacher=target,physical=physical,a=a,task=r['task'])
        if train:
            with np.load(study/'jitter/train'/r['file']) as z:e['jitter']=p(torch.from_numpy(z['translated']))-p(torch.from_numpy(z['clean']))
        items.append(e)
    return items


def ema(x,alpha):
    # x is a batch of independent contiguous observation histories.
    A=torch.full_like(x,1-alpha)
    return affine_scan(initial_zero(A),torch.cat((x[:,:1],alpha*x[:,1:]),1))


def sample(items,rng,B=24,T=56):
    rows=[items[k] for k in rng.integers(len(items),size=B)];starts=[int(rng.integers(len(e['x'])-T+1)) for e in rows]
    v={k:torch.stack([e[k][s:s+T] for e,s in zip(rows,starts)]) for k in ('x','teacher','physical','a')}
    v['goal']=[e['task'] for e in rows];v['jitter']=torch.stack([e['jitter'][rng.integers(6)] for e in rows]);return v


def objective(net,v,lang,am,asd,qs,rng):
    x=v['x'];start=12;y,i=net(x);target=v['teacher'];p=y[:,start:];i0=i[:,start:];z=target[:,start:]
    recon=F.smooth_l1_loss(p,z,beta=.10)
    delta=F.smooth_l1_loss((p[:,1:]-p[:,:-1])/net.delta_scale,(z[:,1:]-z[:,:-1])/net.delta_scale,beta=.7)
    pred=net.actions(p,i0,lang[v['goal']]);a=(v['a'][:,start:]-am)/asd;action=F.smooth_l1_loss(pred,a,beta=.4)
    physical=F.smooth_l1_loss(net.physical(i0), (v['physical'][:,start:]/qs).clamp(-6,6),beta=.5)
    changed=x.clone();t=int(rng.integers(14,x.shape[1]-6));changed[:,t]+=v['jitter'];yj,ij=net(changed)
    consistency=F.smooth_l1_loss((yj[:,t:t+5]-y[:,t:t+5])/net.delta_scale,torch.zeros_like(y[:,t:t+5]),beta=.4)+.2*(ij[:,t:t+5]-i[:,t:t+5]).square().mean()
    loss=recon+.08*delta+.27*action+.13*physical+.09*consistency
    return loss,[float(k.detach()) for k in (recon,delta,action,physical,consistency)]


def run(study,out):
    out.mkdir(exist_ok=True);splits,_=protocol(study);source=DATA/'multichunk/cache/manifest.json'
    spec=dict(source_manifest=file_hash(source),train=len(splits['train']),validation=len(splits['validation']),test=len(splits['unseen']),seeds=[11,22,33],steps=1600,vision='frozen clean DINO single camera, training-fitted token PCA then PCA192. Streaming uses only current RGB and previous visual state.',innovation_dims=64,posterior_dims=192,weights={'reconstruction':1,'velocity':.08,'command':.27,'physical':.13,'shift':.09},controls=['raw192','ema025','ema_bandwidth','v1c (previous frozen protocol)'],parts=['joint','posterior','innovation'],bandwidth_match='validation median posterior-frame RMS speed divided by raw192 RMS speed, nearest among alpha=.04:.02:.80 for each seed',primary_metrics=['unseen normalized command MAE','full-dimensional local turn','within-episode top-three variance','one/two-pixel same-history shift vs real displacement','paired held-color decoding'],purpose='Exploratory test developed after prior results. Same benchmark task set reused.')
    (out/'plan.json').write_text(json.dumps(spec,indent=2));(out/'models').mkdir(exist_ok=True);torch.set_float32_matmul_precision('high')
    if not (out/'projection.pt').exists():fit_projector(study,splits['train'],out)
    pj=Projector(out/'projection.pt');train=cached(splits['train'],pj,study,True);val=cached(splits['validation'],pj,study,False);all_d=torch.cat([e['x'][1::2]-e['x'][:-1:2] for e in train]);ds=all_d.square().mean(0).sqrt().clamp_min(.018);del all_d
    qs=torch.cat([e['physical'] for e in train]).std(0).clamp_min(.0005)
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as f:am,asd=[torch.from_numpy(f[k]).cuda() for k in ('a_mean','a_std')]
    lang=words();hashes={};alphas={};matches={}
    @torch.inference_mode()
    def relative_speed(x,z):return float(torch.diff(z,dim=0).square().mean().sqrt()/torch.diff(x,dim=0).square().mean().sqrt().clamp_min(1e-8))
    grid=np.arange(.04,.81,.02);rates=[]
    for a in grid:rates.append(float(np.median([relative_speed(e['x'],ema(e['x'][None],float(a))[0]) for e in val])))
    for seed in spec['seeds']:
        path=out/'models'/f'state_s{seed}.pt';torch.manual_seed(seed);net=VisualState(ds).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.007);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,spec['steps'],eta_min=.00005);rng=np.random.default_rng(seed+88107)
        if not path.exists():
            for step in range(1,spec['steps']+1):
                batch=sample(train,rng);loss,stats=objective(net,batch,lang,am,asd,qs,rng);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
                if step%200==0:print('state',seed,step,stats,flush=True)
            temp=path.with_suffix('.part');torch.save(dict(state=net.cpu().state_dict(),seed=seed,steps=spec['steps']),temp);temp.replace(path);net.cuda()
        else:net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['state'])
        with torch.inference_mode():
            target=float(np.median([relative_speed(e['x'],net(e['x'][None])[0][0]) for e in val]));k=int(np.argmin(abs(np.array(rates)-target)));alphas[str(seed)]=float(grid[k]);matches[str(seed)]=[target,rates[k]]
            xx=val[0]['x'][:71];bp,bi=net(xx[None]);stream=None;ol=[]
            for xt in xx:
                p,i,stream=net.step(xt[None],stream);ol.append(torch.cat((p,i),-1))
            err=float((torch.cat(ol)-torch.cat((bp,bi),-1)[0]).abs().max());assert err<.002,err
        hashes[path.name]=file_hash(path);print('matched',seed,alphas[str(seed)],matches[str(seed)],'stream discrepancy',err,flush=True)
    tmp=out/'freeze.tmp';tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),plan=file_hash(out/'plan.json'),projection=file_hash(out/'projection.pt'),weights=hashes,alpha=alphas,speeds=matches),indent=2));tmp.replace(out/'freeze.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.previous,a.out)
