"""Distinguish low rank within one trajectory from low rank across many trajectories."""
import argparse
import json
from pathlib import Path
import numpy as np
from anchor import BASE,original


def spectrum(x):
    # Work in sample space; eigenvalues of the Gram matrix match the nonzero
    # covariance spectrum up to a common factor that cancels in both ratios.
    eig=np.linalg.eigvalsh(x@x.T).clip(0,None)[::-1];mass=eig/eig.sum();above=mass[mass>1e-9]
    return dict(top3_variance=float(mass[:3].sum()),participation_ratio=float(1/(mass@mass)),effective_rank=float(np.exp(-(above*np.log(above)).sum())))


def main(base):
    root=BASE.parent.parent;manifest=json.loads((base/'cache/manifest.json').read_text())['splits'];out={}
    for split in ('validation','unseen'):
        stages={k:[] for k in ('raw_dino','ema_dino','inertia','language_surface')}
        for r in manifest[split]:
            p=r['file']
            with np.load(root/'frozen_feats'/p) as z:x=np.concatenate([z['cls'],z['grid'].reshape(len(z['cls']),-1)],1).astype('float32')
            idx=np.linspace(0,len(x)-1,6,dtype=int)
            stages['raw_dino'].append(x[idx]);stages['ema_dino'].append(original.ema(x,.25)[idx]);
            with np.load(root/'encoder_v1c/features_all'/p) as f:stages['inertia'].append(f['trained'][idx].astype('float32'))
            with np.load(base/'cache/episodes'/p) as f:stages['language_surface'].append(f['z'][idx].astype('float32'))
        out[split]={}
        for name,v in stages.items():
            x=np.stack(v);global_center=x.reshape(-1,x.shape[-1]);global_center=global_center-global_center.mean(0)
            within=x-x.mean(1,keepdims=True);within=within.reshape(global_center.shape)
            out[split][name]=dict(episodes=len(v),frames=len(within),all_frames=spectrum(global_center),episode_centered=spectrum(within));print(split,name,out[split][name],flush=True)
    (base/'pooled_rank.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);main(p.parse_args().base)
