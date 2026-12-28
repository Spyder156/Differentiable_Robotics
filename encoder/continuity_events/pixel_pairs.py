"""Re-encode exact official exterior images under a one-pixel intervention on frozen v1c."""
import argparse,hashlib,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from grasp_state import Features
from core import sha,write

def shift(rgb,dy,dx):
    h,w=rgb.shape[:2];ys=np.arange(h).clip(0,h-1);xs=np.arange(w).clip(0,w-1)
    return rgb[(ys-dy).clip(0,h-1)[:,None],(xs-dx).clip(0,w-1)[None,:],:]
def motion(e,t):
    v=hashlib.sha256(f'continuity-pixel-{e}-{t}'.encode()).digest()[0]%4
    return ((-1,0),(0,-1),(1,0),(0,1))[v]
@torch.inference_mode()
def run(root):
    p=root/'pixels';dest=root/'pixel_pairs';dest.mkdir(exist_ok=True)
    net=Features(p/'encoder_v1c_step6000.pt',root/'code/dinov2_base_config.json').eval().cuda()
    with np.load(root/'data/projections.npz') as f:proj={k:torch.tensor(f[k],device='cuda').float() for k in ('mu2','basis2','mu3','basis3')}
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def encode(images):
        out=[]
        for j in range(0,len(images),8):
            x=torch.from_numpy(images[j:j+8].copy()).cuda().permute(0,3,1,2).float()/255
            with torch.autocast('cuda',dtype=torch.bfloat16):v=net((x-mean)/std).half().float()
            out.append(v)
        return torch.cat(out)
    def cells(v):
        cls=(v[:,:256]-proj['mu2'])@proj['basis2']
        grid=(v[:,256:].reshape(-1,16,128)-proj['mu3'])@proj['basis3']
        return torch.cat([cls[:,None],grid],1).reshape(-1,544).half().cpu().numpy()
    fold=[]
    for t in range(10):
        with np.load(p/f'task_{t}.npz') as f:rgb=f['rgb'];idx=f['index'];z=f['z'].astype('float32')
        assert len(idx)==18 and np.all(idx[:,0]==2)
        clean=[];jit=[];cs=[];cellr=[];directions=[]
        for j,(_,task,ep,start) in enumerate(idx):
            unc=encode(rgb[j]);source=torch.tensor(z[j],device='cuda');cs.extend(F.cosine_similarity(unc,source).tolist())
            d=np.array([motion(ep,start-4+k) for k in range(28)])
            shifted=np.stack([shift(a,*xy) for a,xy in zip(rgb[j],d)])
            clean.append(cells(unc));jit.append(cells(encode(shifted)));directions.append(d)
            with np.load(root/'data/episodes'/f'episode_{ep:06d}.npz') as orig:
                ref=orig['inertia'][start-4:start+24].reshape(28,544).astype('float32');new=clean[-1].astype('float32')
                cellr.append(float(np.linalg.norm(new-ref)/(np.linalg.norm(ref)+1e-8)))
            if t==0 and j==0:np.savez_compressed(dest/'example_rgb.npz',index=idx[j],clean=rgb[j],shifted=shifted,offset=d)
        assert min(cs)>.998,(t,min(cs))
        np.savez_compressed(dest/f'task_{t}.npz',index=idx,clean=np.stack(clean),jitter=np.stack(jit),directions=directions)
        fold.append(dict(task=t,windows=len(idx),min_2304_source_cos=min(cs),largest_projected_relative_error=max(cellr)))
        print('pixel pairs',t,fold[-1],flush=True)
    write(dest/'lock.json',dict(tasks=fold,windows=180,paired_frames=5040,sites=17,width=32,spread=1,source=sha(Path(__file__)),native_camera=sha(p/'encoder_v1c_step6000.pt'),projection=sha(root/'data/projections.npz')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
