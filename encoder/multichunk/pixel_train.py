"""Matched late-vision fine-tuning through the full repeated destination/action loss."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from anchor import BASE,components
from grasp_state import Features
from multichunk import Mixer,logits
from train import calibrate,objective,read_episodes,sample,segment_costs,window_batch

VISION=BASE.parent.parent/'encoder_v1c/encoder_v1c_step6000.pt'


class Tail(nn.Module):
    def __init__(self,vision):
        super().__init__();self.layer=vision.backbone.encoder.layer[-1];self.norm=vision.backbone.layernorm;self.cls=vision.cls;self.grid=vision.grid
        self.requires_grad_(False)
        for w in (self.layer.attention.q_proj.weight,self.layer.attention.v_proj.weight):w.requires_grad_(True)
        self.cls.requires_grad_(True);self.grid.requires_grad_(True)

    def forward(self,hidden):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.norm(self.layer(hidden));patches=F.adaptive_avg_pool2d(h[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,768)
            return torch.cat([self.cls(h[:,0]),self.grid(patches).flatten(1)],1).float()

    def selected(self):
        result={}
        for name,w in self.named_parameters():
            if w.requires_grad:
                native=name.replace('layer.','backbone.encoder.layer.11.',1) if name.startswith('layer.') else name
                result[native]=w
        return result


class LastInput(Exception):pass


def normalized(rgb):
    x=torch.from_numpy(np.array(rgb,copy=True)).cuda().permute(0,3,1,2).float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]


@torch.no_grad()
def cache_inputs(vision,rows,cache,index,images):
    cache.mkdir(exist_ok=True,parents=True);stash=[]
    def capture(_module,args):
        stash.append(args[0].detach().half().cpu().numpy());raise LastInput
    hook=vision.backbone.encoder.layer[-1].register_forward_pre_hook(capture)
    try:
        for i,r in enumerate(rows):
            path=cache/f"{r['id']}.npy"
            if path.exists():continue
            offset,n=index[r['id']];tmp=path.with_suffix('.part')
            writer=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float16,shape=(n,257,768))
            for k in range(0,n,8):
                stop=min(k+8,n)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    try:vision.backbone(pixel_values=normalized(images[offset+k:offset+stop]))
                    except LastInput:pass
                writer[k:stop]=stash.pop()
            writer.flush();del writer;tmp.replace(path)
            if i%25==0:print('cached train/validation history',i+1,'of',len(rows),flush=True)
    finally:hook.remove()


def features(tail,path,start,end,grad):
    blocks=np.load(path,mmap_mode='r');outputs=[]
    for k in range(start,end,8):
        x=torch.tensor(np.array(blocks[k:min(end,k+8)],copy=True),device='cuda',dtype=torch.float32)
        if grad:outputs.append(checkpoint(tail,x,use_reentrant=False))
        else:
            with torch.no_grad():outputs.append(tail(x))
    return torch.cat(outputs) if outputs else torch.empty(0,2304,device='cuda')


def replace_feature(e,cache,tail,start,end,grad):
    before=features(tail,cache/f"{e['id']}.npy",0,start,False)
    current=features(tail,cache/f"{e['id']}.npy",start,end,grad)
    return {**e,'inertia':torch.cat((before,current))}


def audit(model,tail,pol,dec,episodes,starts,norm):
    z,h,row,idx,a=window_batch(model,episodes,starts,60);s=model.scores(h,'geometry')[row,idx];rng=np.random.default_rng(209)
    _,cuts=sample(s.detach().cpu().numpy(),'geometry',rng,3)
    _,cf=segment_costs(model,pol,dec,episodes,starts,z,h[row,idx],a,cuts,3,norm,rng,True);ss,tt,age,delta=cf
    loss=(torch.sigmoid(logits(s[ss,tt],age))*delta).mean();selected=tail.selected();g=torch.autograd.grad(loss,selected.values(),retain_graph=True)
    stats={k:float(x.norm()) for k,x in zip(selected,g)}
    if min(stats.values())<=0:raise ValueError('Boundary gradient did not reach all adapted vision parameters')
    return stats


def main(root,steps):
    torch.cuda.set_per_process_memory_fraction(.118)
    torch.set_float32_matmul_precision('high');torch.manual_seed(11);out=root/'pixel_models';out.mkdir(exist_ok=True)
    manifest=json.loads((root/'cache/manifest.json').read_text());train=manifest['splits']['train'];val=manifest['splits']['validation'];rng=np.random.default_rng(7183)
    # Stratify the secondary adaptation cohort across every training task. No outcome selection.
    selected=[]
    for task in sorted({r['task'] for r in train}):
        pool=[r for r in train if r['task']==task];selected.extend(pool[i] for i in rng.permutation(len(pool))[:5])
    index={r['ep']:(r['start'],r['T']) for r in json.loads((BASE.parent.parent/'frames224/index.json').read_text())}
    images=np.load(BASE.parent.parent/'frames224/all_img.npy',mmap_mode='r');cache=root/'pixel_hidden';v=Features(VISION).cuda().eval()
    cache_inputs(v,selected+val,cache,index,images);tail=Tail(v).cuda().eval();del v;torch.cuda.empty_cache()
    frozen=copy.deepcopy(tail).eval();frozen.requires_grad_(False)
    norm={k:torch.tensor(x,device='cuda',dtype=torch.float32) for k,x in dict(np.load(BASE/'norm.npz')).items()};pol,dec=components('cuda')
    src=root/'inertia_models/geometry_s11.pt';warm=torch.load(src,map_location='cuda',weights_only=True);models=[Mixer(2304).cuda(),Mixer(2304).cuda()]
    for model in models:model.load_state_dict(warm['model'])
    base=read_episodes(root/'cache',selected,False);vv=read_episodes(root/'cache',val,False)
    for e in base:e['inertia']=features(frozen,cache/f"{e['id']}.npy",0,len(e['a']),False).half()
    selected_weights=tail.selected();att=[w for n,w in selected_weights.items() if n.startswith('backbone')];heads=[w for n,w in selected_weights.items() if not n.startswith('backbone')]
    opt=[torch.optim.AdamW(models[0].parameters(),lr=.00007),torch.optim.AdamW([{'params':models[1].parameters(),'lr':.00007},{'params':att,'lr':.000002},{'params':heads,'lr':.000004}])]
    history=[];audit_stats={};rng=np.random.default_rng(19893)
    for it in range(1,steps+1):
        ee=[base[i] for i in rng.integers(len(base),size=2)];starts=[10*int(rng.integers((len(e['a'])-60)//10+1)) for e in ee]
        transformed=[replace_feature(e,cache,tail,s,s+60,True) for e,s in zip(ee,starts)];terms=[]
        for j,domain in enumerate((ee,transformed)):
            if it==1 and j==1:audit_stats=audit(models[j],tail,pol,dec,domain,starts,norm)
            loss,stats=objective(models[j],pol,dec,domain,starts,60,'geometry',3,norm,np.random.default_rng(9944+it))
            anchor=loss.new_zeros(())
            if j:
                anchor=torch.stack([F.smooth_l1_loss((d['inertia'][s:s+60]-e['inertia'][s:s+60])/models[j].imu_std,torch.zeros_like(d['inertia'][s:s+60])) for d,e,s in zip(domain,ee,starts)]).mean()
            total=loss+.025*anchor;opt[j].zero_grad(set_to_none=True);total.backward();torch.nn.utils.clip_grad_norm_(list(models[j].parameters())+(list(selected_weights.values()) if j else []),1.);opt[j].step()
            terms.append([*stats,float(anchor.detach())])
        del transformed,domain,total,loss;history.append(terms)
        if it%20==0 or it==1:print('pixel continuation',it,terms,'peak GB',round(torch.cuda.max_memory_reserved()/1e9,2),flush=True)
    for j,label in enumerate(('frozen','adapted')):
        model=models[j].eval();source=tail if j else frozen
        for e in vv:e['inertia']=features(source,cache/f"{e['id']}.npy",0,len(e['a']),False).half()
        threshold,cal=calibrate(model,vv,'geometry');name=f'geometry_{label}_s11';dest=out/f'{name}.pt';tmp=dest.with_suffix('.part')
        vision={k:w.detach().cpu() for k,w in selected_weights.items()} if j else {}
        ck=dict(model=model.state_dict(),mode='geometry',inertia_dim=2304,threshold=threshold,calibration=cal,vision=vision,seed=11,steps=steps,anchor=warm['anchor']);torch.save(ck,tmp);tmp.replace(dest)
        cfg=dict(mode='geometry',seed=11,warm_start_sha256=sha256(src.read_bytes()).hexdigest(),train_ids=[e['id'] for e in base],train_tasks=sorted({e['task'] for e in base}),validation_ids=[e['id'] for e in vv],
                 steps=steps,batch=2,copies=3,window=60,threshold=threshold,calibration=cal,sha256=sha256(dest.read_bytes()).hexdigest(),vision_names=list(vision),
                 pure_boundary_gradient=audit_stats if j else {},peak_reserved_GB=torch.cuda.max_memory_reserved()/1.e9,history=[h[j] for h in history])
        (out/f'{name}.json').write_text(json.dumps(cfg,indent=2));print('sealed',name,threshold,cal,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--steps',type=int,default=140);a=p.parse_args();main(a.root,a.steps)
