"""Project real clean and shifted camera trajectories into common original-source displacement PCs."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from camera import Tail,load_camera,sha,write
from study import Data

@torch.inference_mode()
def export(r):
    ds=Data(r);source=ds.visual(ds.ids['train'],None)[:,0]
    # Group-balanced chart coordinates match the squared-distance metric of the regularizer.
    g=torch.cat([torch.full((256,),.5**.5/256**.5,device='cuda'),torch.full((2048,),.5**.5/2048**.5,device='cuda')])
    d=((source[:,1:]-source[:,:-1])*g).reshape(-1,2304);d=d-d.mean(0);cov=d.T@d/(len(d)-1)
    vals,basis=torch.linalg.eigh(cov);B=basis[:,-3:].flip(1)
    rng=np.random.default_rng(7129)
    ev=ds.ev[ds.ids['withheld']].cpu().numpy();i=int(ds.ids['withheld'][np.flatnonzero(np.any(ev,axis=1))[0]])
    arms={};lock_ids={}
    for p in sorted(r.glob('*_fit_lock.json')):
        lock=json.loads(p.read_text());arms.update(lock['arms']);lock_ids[p.name]=sha(p)
    paths={}
    for tag,a in arms.items():
        if not tag.endswith('_11'):continue
        ck=r/'models'/(tag+'.pt');assert sha(ck)==a['fixed_sha'];net=torch.load(ck,map_location='cuda',weights_only=True)
        tail=None
        if net['camera']:tail=Tail(load_camera(r)).eval();tail.load_state_dict(net['camera'])
        v=ds.visual([i],tail)[0];points=((v-v[0,:1])*g)@B
        paths[tag[:-3]]={'clean':points[0].cpu().tolist(),'jitter':points[1].cpu().tolist(),'lock':a['fixed_sha']}
    write(r/'trajectory_display.json',dict(part='withheld',rule='First withheld window containing a signed switch in archive order',window=ds.plan[i],event=[int(v) for v in ds.ev[i].tolist()],paths=paths,
        source_windows=len(ds.ids['train']),source_fraction=float(vals[-3:].sum()/vals.sum()),source_axes='first three eigenvectors of within-trajectory native single-control displacement over original train camera. RMS metric balances global and spatial groups. Equal axes across cameras; each trace starts at its original clean first picture.',locks=lock_ids))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);export(a.root)
