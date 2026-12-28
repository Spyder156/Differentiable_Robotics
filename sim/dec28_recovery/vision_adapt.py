"""Calibrate an occlusion-aware image tracker on actual source-policy rollouts."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from torch import nn
from vision import load,homographies,xy_from_uv
from landmarks import LandmarkNet,uv_from_maps,images_tensor
def main(root):
    train=lambda p:int(p.stem[1:])<20
    c=sorted((root/'calibration').glob('*.npz'));d=sorted((root/'dagger').glob('*.npz'))
    assert len(c)==26 and len(d)==20
    X,U,W=load([p for p in c if train(p)])
    hom=homographies(U,W);heights=np.median(W[:,:,2],axis=0)
    sites=[(np.min(U,0)-5).clip(0,127),(np.max(U,0)+5).clip(0,127)]
    XX,UU,WW=load([p for p in d if train(p)]);X=np.concatenate([X,XX]);U=np.concatenate([U,UU]);W=np.concatenate([W,WW])
    V,vu,vw=load([p for p in d if not train(p)])
    V=V[::6];vu=vu[::6];vw=vw[::6];site=torch.as_tensor(np.array(sites),device='cuda')
    torch.manual_seed(47);rng=np.random.default_rng(47);net=LandmarkNet().cuda()
    ck=torch.load(root/'locator.pt',weights_only=True);net.load_state_dict(ck['model']);opt=torch.optim.AdamW(net.parameters(),lr=.0006)
    best=float('inf')
    for step in range(901):
        ix=rng.integers(len(X),size=36);im=images_tensor(X[ix],'cuda');pred=net((im*(.9+.2*torch.rand(len(ix),3,1,1,device='cuda'))).clamp(0,1));h,w=pred.shape[-2:]
        uv=torch.as_tensor(U[ix],device='cuda')*pred.new_tensor([(w-1)/127,(h-1)/127]);yy,xx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
        d=(xx-uv[...,0,None,None])**2+(yy-uv[...,1,None,None])**2
        loss=-(pred.flatten(2).log_softmax(-1)*(-d.flatten(2)/2).softmax(-1)).sum(-1).mean()
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0:
            with torch.no_grad():pts=np.concatenate([uv_from_maps(net(images_tensor(batch,'cuda')),(128,128))[0].cpu().numpy()for batch in np.array_split(V,12)])
            err=np.linalg.norm(pts-vu,axis=-1);mm=np.linalg.norm(xy_from_uv(pts,hom)-vw[:,:,:2],axis=-1)*1000
            score=float(np.quantile(err,.90,axis=0).mean()+.4*np.median(err,0).mean())
            if score<best:
                best=score;torch.save(dict(model=net.state_dict(),H=torch.from_numpy(hom),z=torch.as_tensor(heights),step=step),root/'adapted_locator.pt')
                (root/'adapted_locator.json').write_text(json.dumps(dict(step=step,source_views=len(X),heldout_views=len(V),p90_px=np.quantile(err,.9,axis=0).tolist(),plate_median_p90_mm=np.quantile(mm[:,2],[.5,.9]).tolist()),indent=2))
            print(step,score,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
