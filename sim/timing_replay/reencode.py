"""Recompute upstream activations on verified frames and compare the mixer to its recorded output."""
from collections import deque
from pathlib import Path
import sys
import numpy as np
import torch

base=Path('/workspace/aktok/dec29_path_actor')
sys.path[:0]=[str(base/'code'),'/workspace/aktok/multichunk/code','/workspace/encoder']
from study import PathActor,image,words
from policy import Actor
from straight_runtime import VisualStream
from native_anchor import AnchorAssets


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assets=AnchorAssets()
    encoder=image()
    project=VisualStream(None,base/'inputs/projections.npz','cuda')
    parent=Actor().cuda().eval()
    parent.load_state_dict(torch.load(root/'predictive_22.pt',weights_only=True))
    for f in sorted((root/'output').glob('goal*.npz')):
        with np.load(f) as dense:
            frames=dense['rgb']
        with np.load(root/'input'/f.name) as d:
            mode=str(d['mode']); gid=assets.task_id(str(d['instruction']));goal=words()[gid:gid+1]
            ck=torch.load(base/'models'/f'{mode}_22.pt',weights_only=True)['state']
            net=PathActor(mode,ck['basis'],ck['mean']).cuda().eval();net.load_state_dict(ck)
            hist=deque(maxlen=3)
            values={k:[] for k in ('dino','cells','predicted_cells','sensor','reconstructed')}
            measured=d['q']; prev=np.vstack([np.zeros((1,7),np.float32),d['applied'][:-1]])
            for t,rgb in enumerate(frames[:-1]):
                raw=assets.vision_batch([rgb]);cells=project.from_raw(raw)
                z=encoder(cells).half().float()[:,None]
                q=torch.tensor(measured[t],device='cuda')[None,None]
                pa=torch.tensor(prev[t],device='cuda')[None,None]
                s=net.observe(z,None,q,pa,goal,parent)[:,0]
                hist.append(s)
                m=net.mixed(torch.stack([hist[0]]*(3-len(hist))+list(hist),1))[:,-1]
                for k,v in zip(values,(raw,cells,z[:,0],s,m)):
                    values[k].append(v[0].float().cpu().numpy())
            derived=np.stack(values.pop('reconstructed')); logged=d['mixed']
            error=np.abs(derived-logged)
            print(f.name,'max mixer disagreement',error.max(),'exact',np.array_equal(derived,logged),flush=True)
            np.savez_compressed(root/'output'/('signals_'+f.name),**values,goal=goal[0].cpu().numpy(),
                                max_error=error.max(),exact=np.array_equal(derived,logged))
if __name__=='__main__':
    run(Path(sys.argv[1]))
