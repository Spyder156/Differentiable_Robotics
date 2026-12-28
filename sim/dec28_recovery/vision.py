"""Train a three-object camera locator and table homographies from source imagery only."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from torch import nn
from landmarks import LandmarkNet,uv_from_maps,images_tensor

def homographies(uv,xyz):
    hs=[]
    for j in range(3):
        u,v=(uv[:,j]/128).T;x,y=xyz[:,j,:2].T;n=np.ones(len(u));z=np.zeros(len(u))
        A=np.concatenate([np.c_[u,v,n,z,z,z,-x*u,-x*v],np.c_[z,z,z,u,v,n,-y*u,-y*v]])
        hs.append(np.r_[np.linalg.lstsq(A,np.r_[x,y],rcond=None)[0],1].reshape(3,3))
    return np.stack(hs).astype('float32')

def xy_from_uv(uv,H):
    v=np.concatenate([uv/128,np.ones((*uv.shape[:-1],1))],axis=-1)
    xyz=np.einsum('jcd,bjd->bjc',H,v)
    return xyz[:,:,:2]/xyz[:,:,2:]

class Locator:
    def __init__(self,path,device='cuda'):
        ck=torch.load(path,weights_only=True,map_location=device)
        self.device=device;self.net=LandmarkNet().to(device).eval();self.net.load_state_dict(ck['model'])
        self.H=ck['H'].cpu().numpy();self.z=ck['z'].cpu().numpy()

    @torch.inference_mode()
    def __call__(self,rgb):
        pts,conf=uv_from_maps(self.net(images_tensor(rgb,self.device)),(128,128))
        xy=xy_from_uv(pts.cpu().numpy(),self.H)
        return np.concatenate([xy,np.broadcast_to(self.z[None,:,None],(*xy.shape[:2],1))],axis=-1).astype('f'),conf.cpu().numpy()

def load(files):
    images=[];u=[];xyz=[]
    for path in files:
        with np.load(path) as f:images.append(f['rgb']);u.append(f['uv']);xyz.append(f['xyz'])
    return tuple(np.concatenate(a)for a in (images,u,xyz))

def main(root):
    fs=sorted((root/'calibration').glob('g*.npz'));train,uv,world=load([p for p in fs if int(p.stem[1:])<20])
    val,vu,vw=load([p for p in fs if int(p.stem[1:])>=30]);H=homographies(uv,world);z=np.median(world[:,:,2],axis=0)
    torch.manual_seed(43);rng=np.random.default_rng(43);net=LandmarkNet().cuda()
    prev=torch.load(root/'source/landmarks.pt',weights_only=True,map_location='cuda')['model'];net.load_state_dict(prev)
    # Existing white/red mug heads are useful; prior third head located the gripper.
    with torch.no_grad():nn.init.normal_(net.heat.weight[2:3],std=.025);net.heat.bias[2]=0
    opt=torch.optim.AdamW(net.parameters(),lr=.00075);best=1e9
    for step in range(801):
        ix=rng.integers(len(train),size=32);im=images_tensor(train[ix],'cuda')
        # Color jitter is mild to retain the hue identity. The camera geometry is constant.
        pred=net((im*(.88+.24*torch.rand(len(ix),3,1,1,device='cuda'))).clamp(0,1))
        h,w=pred.shape[-2:];t=torch.as_tensor(uv[ix],device='cuda')*pred.new_tensor([(w-1)/127,(h-1)/127])
        yy,xx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
        d=(xx-t[...,0,None,None])**2+(yy-t[...,1,None,None])**2
        loss=-(pred.flatten(2).log_softmax(-1)*(-d.flatten(2)/2).softmax(-1)).sum(-1).mean()
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0:
            with torch.no_grad():
                pts=np.concatenate([uv_from_maps(net(images_tensor(a,'cuda')),(128,128))[0].cpu().numpy()for a in np.array_split(val[::3],12)])
            err=np.linalg.norm(xy_from_uv(pts,H)-vw[::3,:,:2],axis=-1)*1000
            metrics=dict(step=step,median_mm=np.median(err,axis=0).tolist(),p90_mm=np.percentile(err,90,axis=0).tolist())
            score=np.mean(metrics['median_mm'])+.3*np.mean(metrics['p90_mm'])
            if score<best:
                best=score;torch.save(dict(model=net.state_dict(),H=torch.from_numpy(H),z=torch.as_tensor(z),step=step),root/'locator.pt')
                (root/'locator.json').write_text(json.dumps(metrics,indent=2))
            print(metrics,flush=True)
if __name__=='__main__':
    import sys;main(Path(sys.argv[1]))
