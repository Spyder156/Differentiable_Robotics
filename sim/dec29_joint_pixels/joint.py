"""Train ordered policies through the original INERTIA camera's last transformer block."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from grasp_state import Features
from study import Policy, KINDS, SEEDS, HISTORY, LOW, HIGH
from report import cluster

def save_json(path, value):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)

def features(root):
    return Features(root/'encoder_v1c_step6000.pt',Path(__file__).with_name('dinov2_base_config.json')).cuda().eval()

def final_block(full):
    return list(full.backbone.encoder.layer.children())[-1]

class Tail(nn.Module):
    def __init__(self, camera):
        super().__init__()
        self.block=final_block(camera)
        self.norm=camera.backbone.layernorm
        self.cls=camera.cls
        self.grid=camera.grid

    def forward(self, hidden):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=self.norm(self.block(hidden.float()))
            patch=F.adaptive_avg_pool2d(x[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4)
            grid=self.grid(patch.permute(0,2,3,1).reshape(-1,16,768))
            return torch.cat((self.cls(x[:,0]),grid.flatten(1)),1).float()

@torch.inference_mode()
def cache(root):
    camera=features(root);tail=Tail(camera)
    dest=root/'cache';dest.mkdir(exist_ok=True)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    for task in range(40):
        source=root/'shards'/f'task_{task}.npz'
        until=time.monotonic()+7200
        while not source.exists():
            if time.monotonic()>until:raise TimeoutError(source)
            time.sleep(2)
        target=dest/f'task_{task}'
        if target.with_suffix('.json').exists():continue
        with np.load(source) as f:
            rgb=f['rgb'];ix=f['index'];expect=f['z'].astype(np.float32)
            aux={k:f[k] for k in ('q','actions','prev','index')}
        n,w=rgb.shape[:2]
        store=np.lib.format.open_memmap(target.with_suffix('.npy'),mode='w+',dtype='float16',shape=(n,w,257,768))
        pre=[];zs=[];ref=[];source_cos=[];cache_cos=[]
        hook=final_block(camera).register_forward_pre_hook(lambda module,args:pre.append(args[0].detach()))
        images=rgb.reshape(-1,224,224,3)
        try:
            for offset in range(0,len(images),8):
                raw=torch.tensor(images[offset:offset+8],device='cuda').permute(0,3,1,2).float()/255
                with torch.autocast('cuda',dtype=torch.bfloat16):original=camera((raw-mean)/std).float()
                h=pre.pop();small=h.half()
                store.reshape(-1,257,768)[offset:offset+len(raw)]=small.cpu().numpy()
                cached=tail(small);pre.clear()
                orig=torch.from_numpy(expect.reshape(-1,2304)[offset:offset+len(raw)]).cuda()
                cache_cos.extend(F.cosine_similarity(original,cached).tolist());source_cos.extend(F.cosine_similarity(original,orig).tolist())
                zs.append(cached.half().cpu().numpy())
        finally:hook.remove()
        store.flush();del store
        if min(source_cos)<.998 or min(cache_cos)<.998:raise ValueError((task,min(source_cos),min(cache_cos)))
        np.savez(target.with_suffix('.npz'),**aux,z=np.concatenate(zs).reshape(n,w,2304))
        save_json(target.with_suffix('.json'),dict(windows=n,source_min=min(source_cos),cache_min=min(cache_cos)))
        print('cached',task,len(ix),min(cache_cos),flush=True)

class Windows:
    def __init__(self,root):
        self.h=[];self.route=[];coll={k:[] for k in ('q','actions','prev','index','z')}
        for t in range(40):
            stem=root/'cache'/f'task_{t}'
            self.h.append(np.load(stem.with_suffix('.npy'),mmap_mode='r'))
            with np.load(stem.with_suffix('.npz')) as f:
                for k,v in coll.items():v.append(f[k])
                self.route.extend((t,j) for j in range(len(f['index'])))
        self.fields={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in coll.items()}
        self.index=self.fields['index'].cpu().numpy()
        with np.load(root/'text_clip.npz') as f:
            l=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.words=torch.from_numpy(l).float().cuda()
        self.train,self.val,self.test=[np.flatnonzero(self.index[:,0]==i) for i in range(3)]

    def batch(self,ids,tail):
        ids=np.asarray(ids)
        if tail is None:
            z=self.fields['z'][ids].float()
        else:
            h=np.stack([self.h[t][r] for t,r in (self.route[i] for i in ids)])
            hidden=torch.from_numpy(h).cuda().flatten(0,1)
            z=tail(hidden).reshape(len(ids),-1,2304)
        return z,self.fields['q'][ids].float(),self.fields['prev'][ids].float(),self.words[self.index[ids,1]],self.fields['actions'][ids].float()

def spectrum(x):
    a=torch.cat(x,0).float()
    a=a-a.mean(0)
    # The Gram eigenvalues match the nonzero eigenvalues of the full-space covariance.
    s=torch.linalg.eigvalsh(a@a.T).clamp_min(0).flip(0)
    p=s/s.sum().clamp_min(1e-12)
    return dict(total_vectors=len(a),top_three_share=float(p[:3].sum()),participation_rank=float(1/p.square().sum()),
                entropy_rank=float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum())))

@torch.no_grad()
def evaluate(net,ds,ids,kind,tail,detail=False):
    errs=[];cuts=[];tangents=[];visual=[]
    for start in range(0,len(ids),4 if tail is not None else 32):
        ii=ids[start:start+(4 if tail is not None else 32)]
        b=ds.batch(ii,tail)
        score,di,tok,h=net.observe(*b[:4]);_,cut=net.distribution(score,di,kind)
        pred=net.trajectories(tok,h,cut[:,None])[:,0]
        y=(b[-1]-net.am)/net.ast
        errs.extend((pred-y).abs().mean((1,2)).tolist());cuts.extend(cut.tolist())
        if detail:
            u=(b[0][:,HISTORY:]-net.zm)/net.zs
            z=u+net.enrich(h)
            # Each fixed interval comes from the same demonstration. No differences cross episodes.
            for data,out in ((u,visual),(z,tangents)):
                v=F.normalize(data[:,1:]-data[:,:-1],dim=-1,eps=1e-6)
                out.append((v[:,1:]-v[:,:-1])[:,(2,8,14,20)].flatten(0,1))
    groups=ds.index[ids,1]
    avg=np.mean([np.mean(np.asarray(errs)[groups==t]) for t in np.unique(groups)])
    if detail:return dict(error=errs,cut=cuts,visual=spectrum(visual),mixed=spectrum(tangents),balanced=float(avg))
    return float(avg)

def fit(root,ds,seed,kind,joint,steps):
    label=('joint' if joint else 'frozen')+f'_{kind}_{seed}'
    path=root/'models'/label
    if path.with_suffix('.json').is_file():return
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    base=torch.load(root/'parents'/f'full_coverage_{seed}.pt',weights_only=True,map_location='cuda')
    net=Policy({k:base[k] for k in ('zm','zs','qm','qs','am','ast')},ds.words.shape[1]).cuda()
    net.load_state_dict(base);tail=Tail(features(root)) if joint else None
    # Common source-only calibration for the warm motor before any tuning.
    with torch.no_grad():
        aa=[]
        for st in range(0,len(ds.train),64):
            b=ds.batch(ds.train[st:st+64],None);aa.append(net.observe(*b[:4])[0][:,LOW:HIGH].flatten())
        net.threshold.copy_(torch.quantile(torch.cat(aa),.85))
    groups=[dict(params=net.parameters(),lr=0.00012)]
    if joint:groups.append(dict(params=tail.parameters(),lr=0.000009))
    opt=torch.optim.AdamW(groups,weight_decay=.005);trace=[];best=float('inf');grad={}
    for t in range(steps+1):
        if t%100==0 or t==steps:
            val=evaluate(net,ds,ds.val,kind,tail);trace.append([t,val])
            if val<best:
                best=val;chosen=t
                temp=path.with_suffix('.tmp')
                torch.save(dict(motor=net.state_dict(),camera=tail.state_dict() if joint else None),temp);temp.replace(path.with_suffix('.pt'))
        if t==steps:break
        ids=rng.choice(ds.train,4,replace=False);b=ds.batch(ids,tail)
        loss,_=net(b,kind);opt.zero_grad();loss.backward()
        if t==0:
            grad['mixer']=float(net.memory.weight_hh_l0.grad.norm())
            if joint:
                for name,mod in [('last_block',tail.block),('cls',tail.cls),('grid',tail.grid)]:
                    grad[name]=float(sum(p.grad.float().square().sum() for p in mod.parameters() if p.grad is not None).sqrt())
                    if not np.isfinite(grad[name]) or grad[name]==0:raise ValueError((name,grad))
        nn.utils.clip_grad_norm_(net.parameters(),2)
        if joint:nn.utils.clip_grad_norm_(tail.parameters(),1)
        opt.step()
    saved=torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cuda')
    net.load_state_dict(saved['motor'])
    if joint:tail.load_state_dict(saved['camera'])
    test=evaluate(net,ds,ds.test,kind,tail,True)
    save_json(path.with_suffix('.json'),dict(seed=seed,phase='joint' if joint else 'frozen',kind=kind,steps=steps,selected=chosen,
             source_gradient=grad,validation=trace,test=test))
    print(label,'selected',chosen,'test',test['balanced'],flush=True)

def summary(root,ds):
    out={};delta={};rank={}
    tasks=ds.index[ds.test,1]
    for phase in ('frozen','joint'):
        for kind in KINDS:
            files=[json.loads((root/'models'/f'{phase}_{kind}_{s}.json').read_text()) for s in SEEDS]
            y=np.mean([f['test']['error'] for f in files],axis=0)
            key=phase+'_'+kind;out[key]=cluster(y,tasks);delta[key]=y
            rank[key]={k:{m:float(np.mean([f['test'][k][m] for f in files])) for m in ('top_three_share','participation_rank','entropy_rank')} for k in ('visual','mixed')}
    pairs=[('joint_'+k,'frozen_'+k) for k in KINDS]+[(p+'_geometry',p+'_'+k) for p in ('joint','frozen') for k in ('fixed','direct')]
    save_json(root/'summary.json',dict(arms=out,comparisons={a+'__minus__'+b:cluster(delta[a]-delta[b],tasks) for a,b in pairs},ranks=rank,
                training_windows=len(ds.train),validation_windows=len(ds.val),test_windows=len(ds.test),fits=18,all_heldout_tasks=len(np.unique(tasks))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=['cache','fit']);a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode=='cache':cache(a.root)
    else:
        (a.root/'models').mkdir(exist_ok=True);ds=Windows(a.root)
        for seed in SEEDS:
            for kind in KINDS:
                for joint in (False,True):fit(a.root,ds,seed,kind,joint,400)
        summary(a.root,ds)
