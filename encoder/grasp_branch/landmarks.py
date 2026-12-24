"""Learn white-mug, red-mug and gripper image landmarks from training renders.

The exported tracker consumes RGB only. Its positions are in the original
upright camera image's x,y pixel coordinates, ordered white, red, gripper.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv(inp,out,stride=1):
    return nn.Sequential(nn.Conv2d(inp,out,3,stride,1,bias=False), nn.GroupNorm(4,out), nn.GELU(),
                         nn.Conv2d(out,out,3,1,1,bias=False),nn.GroupNorm(4,out),nn.GELU())


class LandmarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse=conv(5,24,2)
        self.context=conv(24,48,2)
        self.deep=conv(48,64,2)
        self.up=conv(64+48,48)
        self.refine=conv(48+24,32)
        self.heat=nn.Conv2d(32,3,1)

    def forward(self,images):
        _,_,h,w=images.shape
        y,x=torch.meshgrid(torch.linspace(-1,1,h,device=images.device),
                           torch.linspace(-1,1,w,device=images.device),indexing='ij')
        pos=torch.stack([x,y])[None].expand(len(images),-1,-1,-1)
        a=self.coarse(torch.cat([images,pos],1))
        b=self.context(a)
        c=self.deep(b)
        mid=self.up(torch.cat([b,F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False)],1))
        return self.heat(self.refine(torch.cat([a,F.interpolate(mid,size=a.shape[-2:],mode='bilinear',align_corners=False)],1)))


def uv_from_maps(maps, input_hw):
    b,k,h,w=maps.shape
    y,x=torch.meshgrid(torch.arange(h,device=maps.device),torch.arange(w,device=maps.device),indexing='ij')
    grid=torch.stack([x,y],-1).reshape(1,1,h*w,2)
    logits=maps.flatten(2)
    peak=grid[0,0][logits.argmax(2)]
    close=(grid-peak[:,:,None]).square().sum(-1)<=16
    weights=logits.masked_fill(~close,-1e5).softmax(-1)
    uv=(grid*weights[...,None]).sum(-2)
    size=maps.new_tensor([input_hw[1]-1,input_hw[0]-1])
    return uv*size/maps.new_tensor([w-1,h-1]),logits.softmax(-1).amax(-1)


def images_tensor(rgb,device):
    return torch.as_tensor(np.ascontiguousarray(rgb),device=device).permute(0,3,1,2).float()/255


def train(args):
    files=sorted(p for directory in args.aux for p in directory.glob('*.npz'))
    if not files:raise ValueError('No auxiliary train-pose images')
    xs=[];ys=[];groups=[]
    for f in files:
        with np.load(f) as z:
            rgb,uv=z['rgb'],z['uv']
            if rgb.ndim==3:rgb=rgb[None];uv=uv[None]
            if uv.shape!=(len(rgb),3,2):raise ValueError(f'Invalid training targets in {f}')
            ids=np.asarray(z['init']).reshape(-1)
            if len(ids)==1:ids=np.repeat(ids,len(rgb))
            if len(ids)!=len(rgb):raise ValueError('Missing auxiliary group IDs')
            xs.append(rgb);ys.append(uv.astype('float32'));groups.extend(ids.tolist())
    groups=np.asarray(groups);unique=np.unique(groups)
    if len(unique)<3:raise ValueError('Expected at least three independent auxiliary training-pose groups')
    rng=np.random.default_rng(801);ordered=rng.permutation(unique)
    val_groups=ordered[:max(1,len(ordered)//6)]
    train_idx=np.where(~np.isin(groups,val_groups))[0];val_idx=np.where(np.isin(groups,val_groups))[0]
    images=np.concatenate(xs);points=np.concatenate(ys);hh,ww=images.shape[1:3]
    if min(hh,ww)<32:raise ValueError('Unexpected image resolution')
    torch.manual_seed(37);device='cuda'
    net=LandmarkNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    best=np.inf
    args.out.parent.mkdir(exist_ok=True,parents=True)
    for step in range(1,args.steps+1):
        idx=rng.choice(train_idx,size=min(32,len(train_idx)),replace=False)
        x=images_tensor(images[idx],device);uv=torch.tensor(points[idx],device=device)
        # Exchange camera sides in training while keeping mug semantics unchanged.
        flip=torch.rand(len(x),device=device)<.5
        x[flip]=x[flip].flip(-1);uv[flip,:,0]=ww-1-uv[flip,:,0]
        gain=.9+.2*torch.rand(len(x),3,1,1,device=device)
        maps=net((gain*x).clamp(0,1));h,w=maps.shape[-2:]
        centers=uv*maps.new_tensor([(w-1)/(ww-1),(h-1)/(hh-1)])
        gy,gx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        dist=(gx-centers[...,0,None,None]).square()+(gy-centers[...,1,None,None]).square()
        valid=(torch.isfinite(centers).all(-1)&(centers>=0).all(-1)&(centers<=maps.new_tensor([w-1,h-1])).all(-1))
        target=(-dist[valid].flatten(1)/2).softmax(1)
        loss=-(target*maps[valid].flatten(1).log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%100==0 or step==args.steps:
            with torch.no_grad():
                est=[uv_from_maps(net(images_tensor(images[v],device)),(hh,ww))[0].cpu().numpy() for v in np.array_split(val_idx,max(1,(len(val_idx)+31)//32))]
            errors=np.linalg.norm(np.concatenate(est)-points[val_idx],axis=-1)
            med=np.nanmedian(errors,axis=0);score=float(np.mean(med))
            print('landmarks',step,'median px',med.round(2),'p90',np.nanpercentile(errors,90,axis=0).round(2),flush=True)
            if score<best:
                best=score
                meta=dict(median_px=med.tolist(),p90_px=np.nanpercentile(errors,90,axis=0).tolist(),
                          train_groups=sorted(set(groups[train_idx].tolist())),val_groups=sorted(val_groups.tolist()),
                          n_train=len(train_idx),n_val=len(val_idx),step=step)
                tmp=args.out.with_suffix('.part');torch.save(dict(model=net.state_dict(),meta=meta),tmp);tmp.replace(args.out)
                args.out.with_suffix('.json').write_text(json.dumps(meta,indent=2))


class LandmarkTracker:
    def __init__(self,checkpoint,device='cuda'):
        self.device=device
        ck=torch.load(checkpoint,weights_only=True,map_location=device)
        self.model=LandmarkNet().to(device).eval();self.model.load_state_dict(ck['model'])

    @torch.inference_mode()
    def __call__(self,rgb):
        uv=[];conf=[]
        for start in range(0,len(rgb),32):
            x=images_tensor(rgb[start:start+32],self.device)
            pts,p=uv_from_maps(self.model(x),x.shape[-2:]);uv.append(pts.cpu().numpy());conf.append(p.cpu().numpy())
        return np.concatenate(uv),np.concatenate(conf)


def extract(args):
    tracker=LandmarkTracker(args.weights)
    args.out.mkdir(exist_ok=True,parents=True)
    stamp=args.weights.stat().st_mtime_ns
    for p in sorted(args.prefixes.glob('*.npz')):
        dest=args.out/p.name
        if dest.exists():
            with np.load(dest) as old:
                if int(old['tracker_stamp'])==stamp and int(old['sample_stamp'])==p.stat().st_mtime_ns:continue
        with np.load(p) as z:
            rgb=z['rgb'];uv,confidence=tracker(rgb)
        temp=dest.with_suffix('.part')
        with temp.open('wb') as f:
            np.savez(f,uv=uv,confidence=confidence,hw=rgb.shape[1:3],tracker_stamp=stamp,sample_stamp=p.stat().st_mtime_ns)
        temp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('--aux',type=Path,nargs='+',required=True);t.add_argument('--out',type=Path,required=True);t.add_argument('--steps',type=int,default=700)
    e=sub.add_parser('extract');e.add_argument('--weights',type=Path,required=True);e.add_argument('--prefixes',type=Path,required=True);e.add_argument('--out',type=Path,required=True)
    args=p.parse_args();(train if args.command=='train' else extract)(args)
