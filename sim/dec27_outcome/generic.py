"""Unindexed camera features and an explicit color cue, without named detections."""
from pathlib import Path
import json,sys
import torch
import numpy as np
import fit
from native_anchor import AnchorAssets

@torch.inference_mode()
def extract(root,projection):
    folder=root/'generic';folder.mkdir(exist_ok=True)
    assets=AnchorAssets()
    with np.load(projection) as f:
        mu,bc,mp,bp=[torch.as_tensor(f[k],device='cuda') for k in ['mu0','basis0','mu1','basis1']]
    for p in sorted((root/'native').glob('*.npz')):
        dest=folder/p.name
        if dest.exists():continue
        with np.load(p) as f:
            frames=f['rgb']
        grid=(frames.reshape(len(frames),8,16,8,16,3).mean((2,4))/255).reshape(len(frames),-1)
        parts=[]
        for i in range(0,len(frames),24):
            z=assets.vision_batch(frames[i:i+24]);cls=(z[:,:768]-mu)@bc
            patch=(z[:,768:].reshape(-1,16,768)-mp)@bp
            parts.append(torch.cat([cls,patch.flatten(1)],1).half().cpu().numpy())
        with dest.with_suffix('.part').open('wb') as f:np.savez_compressed(f,grid=grid.astype('e'),dino=np.concatenate(parts))
        dest.with_suffix('.part').replace(dest)

def generic_batch(rows,mode,device):
    (x,y,hit),m=base_batch(rows,'proprio',device)
    z=np.stack([r[mode.split('_')[0]] for r in rows]).astype('f')
    z=np.repeat(z,2,axis=0);z=np.concatenate((z,np.diff(z,axis=1,prepend=z[:,:1])),axis=-1)
    cue=torch.as_tensor(m[:,3],device=device,dtype=torch.float32)[:,None,None].expand(-1,x.shape[1],-1)
    return (torch.cat((torch.from_numpy(z).to(device),x,cue),dim=-1),y,hit),m

def run(root):
    modes=('grid_geometry','grid_scalar','dino_geometry','dino_scalar')
    datasets=[]
    for lo,hi in [(0,12),(30,34),(38,46)]:
        fs=sorted(p for p in (root/'inputs').glob('*.npz') if lo<=int(p.stem[1:3])<hi)
        rows=fit.read(fs)
        for path,row in zip(fs,rows):
            with np.load(root/'generic'/path.name) as f:row.update({k:f[k] for k in f.files})
        datasets.append(rows)
    fit.batch=generic_batch
    class GenericModel(BaseModel):
        def __init__(self,d,mode):
            super().__init__(d,mode.split('_')[-1])
    fit.Model=GenericModel
    out={}
    for mode in modes:
        fit.train(root,mode,datasets[0],datasets[1],'cuda')
        out[mode]=fit.evaluate(root,mode,datasets[2],'cuda')
        (root/'generic_results.json').write_text(json.dumps(out,indent=2))
base_batch=fit.batch;BaseModel=fit.Model
if __name__=='__main__':
    root=Path(sys.argv[1]);extract(root,sys.argv[2]);run(root)
