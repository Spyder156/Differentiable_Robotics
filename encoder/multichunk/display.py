"""Export actual RGB and time-aligned latent paths for predetermined held-out demonstrations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anchor import BASE,original
from multichunk import Mixer
from offline import hard


def fit_axes(values):
    x=torch.from_numpy(np.concatenate(values)).float()
    center=x.mean(0)
    y=x-center
    torch.manual_seed(124)
    _,singular,basis=torch.pca_lowrank(y,q=7,center=False,niter=4)
    return center.numpy(),basis[:,:3].numpy(),(singular[:3].square()/y.square().sum()).tolist()


def dimensions(path):
    speed=np.diff(path,axis=0)
    angle_dot=(speed[1:]*speed[:-1]).sum(-1)
    den=np.linalg.norm(speed[1:],axis=1)*np.linalg.norm(speed[:-1],axis=1)
    turn=np.arccos((angle_dot[den>1.e-6]/den[den>1.e-6]).clip(-1,1))*180/np.pi
    return dict(median_frame_turn_degrees=float(np.median(turn)),rms_step=float(np.sqrt(np.mean(np.sum(speed**2,axis=1)))))


@torch.inference_mode()
def main(base):
    root=BASE.parent.parent
    out=base/'display'
    out.mkdir(exist_ok=True)
    manifest=json.loads((base/'cache/manifest.json').read_text())['splits']
    train=manifest['train'][:64]
    test=manifest['unseen'][:2]
    models={}
    for family,arm in [('models','geometry'),('models','free'),('inertia_models','geometry'),('inertia_models','free')]:
        key=('fusion_' if family=='inertia_models' else '')+arm
        ck=torch.load(base/family/f'{arm}_s11.pt',map_location='cpu',weights_only=True)
        model=Mixer(ck.get('inertia_dim',0)).eval()
        model.load_state_dict(ck['model'])
        models[key]=(model,arm,ck['threshold'])
    samples={}
    stored=[]
    for row in [*train,*test]:
        filename=row['file']
        with np.load(root/'frozen_feats'/filename) as source:
            raw=np.concatenate([source['cls'],source['grid'].reshape(len(source['cls']),-1)],axis=1).astype('float32')
        with np.load(root/'encoder_v1c/features_all'/filename) as source:
            inertia=source['trained'].astype('float32')
        with np.load(base/'cache/episodes'/filename) as episode:
            surface=episode['z'].astype('float32');action=episode['a'].astype('float32');q=episode['q'].astype('float32')
        paths=dict(raw_dino=raw,smoothed_dino=original.ema(raw,.25),inertia=inertia,language_surface=surface)
        scores={};boundaries={}
        prev=np.concatenate([np.zeros((1,7),'float32'),action[:-1]])
        for key,(model,mode,threshold) in models.items():
            h,_=model.sequence(*[torch.from_numpy(v)[None] for v in (surface,q,prev)],inertia=torch.from_numpy(inertia)[None] if model.inertia_dim else None)
            path=h[0].numpy();score=model.scores(h,mode).numpy()
            paths[key]=path;scores[key]=score[0].round(5).tolist()
            boundaries[key]=np.flatnonzero(hard(score,mode,threshold,'native')[0]).tolist()
            boundaries[key+'_quota40']=np.flatnonzero(hard(score,mode,threshold,'quota40')[0]).tolist()
        if row in train:
            idx=np.linspace(0,len(action)-1,12,dtype=int)
            for key,values in paths.items():
                if key!='smoothed_dino':samples.setdefault(key,[]).append(values[idx].copy())
        else:
            boundaries['fixed10']=list(range(0,len(action),10))
            stored.append((row,paths,scores,boundaries,action,q))
    axes={key:fit_axes(samples[key]) for key in samples};axes['smoothed_dino']=axes['raw_dino']
    index={r['ep']:r['start'] for r in json.loads((root/'frames224/index.json').read_text())}
    images=np.load(root/'frames224/all_img.npy',mmap_mode='r');tasks=json.loads((root/'tasks.json').read_text())
    export=dict(selection='First two task-held-out demonstration filenames. Each axis fit uses 12 equally spaced frames from the first 64 training manifest episodes.',
                source='Raw and smoothed DINO share identical axes fitted to raw training features. Other stages use their own training-only PCA. Paths depict sampled trajectories, not an estimate of manifold dimension.',
                explained_variance={key:v[2] for key,v in axes.items()},train_ids=[r['id'] for r in train],episodes=[])
    for row,paths,scores,bounds,actions,q in stored:
        ep=row['id'];offset=index[ep];frames=[]
        for t in np.linspace(0,len(actions)-1,18,dtype=int):
            filename=f'ep{ep:04d}_t{t:04d}.webp';Image.fromarray(images[offset+t]).save(out/filename,quality=88)
            frames.append(dict(frame=int(t),image=filename))
        xyz={key:(((x-axes[key][0])@axes[key][1]).round(4).tolist()) for key,x in paths.items()}
        export['episodes'].append(dict(episode=ep,task=row['task'],instruction=tasks[str(row['task'])],frames=frames,xyz=xyz,
            full_space={key:dimensions(x) for key,x in paths.items()},scores=scores,boundaries=bounds,
            gripper_command=actions[:,6].tolist(),finger_aperture=(q[:,6]-q[:,7]).round(5).tolist()))
    (out/'trajectories.json').write_text(json.dumps(export,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);main(p.parse_args().base.resolve())
