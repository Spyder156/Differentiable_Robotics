"""Image-only localization of a corrective mug grasp in a calibrated workspace."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LOCAL = np.array([-.052, 0., .067])


class Localizer(nn.Module):
    """Predict a dense grasp heatmap at half camera resolution."""

    def __init__(self):
        super().__init__()
        def conv(cin, cout, stride=1):
            return nn.Sequential(nn.Conv2d(cin,cout,3,stride,1), nn.GroupNorm(4,cout), nn.SiLU())
        self.stem = nn.Sequential(conv(3,24,2),conv(24,24))
        self.body = nn.Sequential(conv(24,48,2),conv(48,48),conv(48,64,2),conv(64,64))
        self.head = nn.Sequential(conv(88,32),nn.Conv2d(32,1,1))

    def forward(self, images):
        shallow = self.stem(images)
        deep = F.interpolate(self.body(shallow),size=shallow.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(torch.cat([shallow,deep],dim=1))[:,0]


def pixels_to_world(uv, matrix, z):
    """Intersect each camera ray with the horizontal grasp plane."""
    u,v = (127-uv).T
    a,b,c = matrix[:3]
    rows = np.stack([a-u[:,None]*c,b-v[:,None]*c],axis=1)
    return np.linalg.solve(rows[:,:,:2],(-rows[:,:,2]*z-rows[:,:,3])[...,None])[...,0]


def camera_points(xyz, matrix):
    p = np.c_[xyz,np.ones(len(xyz))]@matrix.T
    return 127 - p[:,:2]/p[:,2:3]


def extract_maps(scores):
    n,h,w=scores.shape
    indices=scores.flatten(1).argmax(1)
    gy,gx=torch.meshgrid(torch.arange(h,device=scores.device),torch.arange(w,device=scores.device),indexing='ij')
    local=(gx-indices[:,None,None]%w).abs().le(4)&(gy-indices[:,None,None]//w).abs().le(4)
    prob=scores.masked_fill(~local,-1e4).flatten(1).softmax(-1).reshape(n,h,w)
    uv=torch.stack([(prob*gx).sum((1,2)),(prob*gy).sum((1,2))],1)*2+.5
    return uv, scores.flatten(1).softmax(1).amax(1)


class RetryTarget:
    def __init__(self, weights,device='cuda'):
        ck=torch.load(weights,map_location=device,weights_only=True)
        self.device=device
        self.model=Localizer().to(device).eval()
        self.model.load_state_dict(ck['model'])
        self.matrix=np.asarray(ck['camera'])
        self.height=ck['height']

    @torch.inference_mode()
    def estimate(self,rgb):
        xyz=[];conf=[]
        for start in range(0,len(rgb),32):
            a=torch.from_numpy(np.asarray(rgb[start:start+32]).copy()).to(self.device).permute(0,3,1,2).float()/255
            if a.shape[-2:]!=(128,128):
                a=F.interpolate(a,size=(128,128),mode='bilinear',align_corners=False)
            uv,c=extract_maps(self.model(a))
            xyz.append(pixels_to_world(uv.cpu().numpy(), self.matrix,self.height))
            conf.append(c.cpu().numpy())
        return np.concatenate(xyz),np.concatenate(conf)


def train(args):
    files=sorted(args.aux.glob('base_*.npz'))
    assert len(files)==30
    images=[]; world=[];groups=[]
    for f in files:
        with np.load(f) as z:
            images.append(z['rgb']);world.append(z['xyz']+z['rot']@LOCAL)
            matrix=z['transform'];groups.extend([int(z['init'])]*len(z['rgb']))
    groups=np.asarray(groups)
    # Base IDs 27–29 are internal calibration checks. Native gate validation starts at 30.
    train_ids=np.where(groups<27)[0];valid_ids=np.where(groups>=27)[0]
    world=np.concatenate(world)
    height=float(np.median(world[train_ids,2]))
    uv=camera_points(world,matrix)
    rgb=torch.from_numpy(np.concatenate(images)).cuda().permute(0,3,1,2)
    centers=torch.tensor((uv-.5)/2,dtype=torch.float32,device='cuda')
    gy,gx=torch.meshgrid(torch.arange(64,device='cuda'),torch.arange(64,device='cuda'),indexing='ij')
    torch.manual_seed(37);rng=np.random.default_rng(37)
    m=Localizer().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    best=float('inf')
    for step in range(1,args.steps+1):
        ids=rng.choice(train_ids,32);x=rgb[ids].float()/255
        gain=.9+.2*torch.rand(len(ids),3,1,1,device='cuda')
        a=m((x*gain).clamp(0,1))
        xy=centers[ids]
        d=(gx-xy[:,0,None,None]).square()+(gy-xy[:,1,None,None]).square()
        target=(-d/2).flatten(1).softmax(1)
        loss=-(target*a.flatten(1).log_softmax(1)).sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
        if step%200==0 or step==args.steps:
            with torch.no_grad():
                coords=torch.cat([extract_maps(m(rgb[g].float()/255))[0] for g in np.array_split(valid_ids,6)])
            estimate=pixels_to_world(coords.cpu().numpy(),matrix,height)
            err=np.linalg.norm(estimate-world[valid_ids,:2],axis=1)
            med=float(np.median(err))
            print(step,'validation median/p90 mm',np.round(1000*np.quantile(err,[.5,.9]),2),flush=True)
            if med<best:
                best=med
                torch.save(dict(model=m.state_dict(),height=height,camera=matrix.tolist(),step=step,
                                aux_train=len(train_ids),aux_val=len(valid_ids),median_m=med),args.weights)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('aux',type=Path);p.add_argument('weights',type=Path);p.add_argument('--steps',type=int,default=1800)
    train(p.parse_args())
