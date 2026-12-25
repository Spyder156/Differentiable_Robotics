"""Cache the anchor's causal language-conditioned episode states and predicted plans."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from anchor import BASE,components,original,D


@torch.inference_mode()
def run(root,out):
    surf,pol,_=components('cuda',True);folder=out/'episodes';folder.mkdir(parents=True,exist_ok=True)
    norm=dict(np.load(BASE/'norm.npz'));text=dict(np.load(root/'text_clip.npz'))
    files=sorted((root/'frozen_feats').glob('episode_*.npz'));rows=[]
    for p in files:
        with np.load(p) as f:rows.append(dict(file=p.name,task=int(f['task_index']),id=int(f['episode_index'])))
    pool=[r for r in rows if r['task']>=10];held=[r for r in rows if r['task']<10];order=np.random.default_rng(1).permutation(len(pool));n=len(pool)//10
    splits={'train':[pool[i] for i in order[n:]],'validation':[pool[i] for i in order[:n]],'unseen':held}
    receipt=dict(splits=splits,anchor={key:sha256((BASE/key).read_bytes()).hexdigest() for key in ('model.pt','policy.pt','norm.npz')})
    (out/'manifest.json').write_text(json.dumps(receipt));print('split',[(k,len(v)) for k,v in splits.items()],flush=True)
    order=[r for s in ['train','validation','unseen'] for r in splits[s]]
    for i,r in enumerate(order):
        dest=folder/r['file']
        if dest.exists():continue
        p=root/'frozen_feats'/r['file'];task=r['task']
        with np.load(p) as f:
            a=f['actions'].astype('float32');q=f['state'].astype('float32');x=original.ema(np.concatenate([f['cls'],f['grid'].reshape(len(a),-1)],axis=1).astype('float32'),.25)
        x=torch.from_numpy((x-norm['x_mean'])/norm['x_std']).cuda()[None]
        z=surf(x,torch.ones(x.shape[:2],device='cuda',dtype=torch.bool),torch.tensor(text['tokens'][[task]],device='cuda',dtype=torch.float32),torch.tensor(text['mask'][[task]],device='cuda',dtype=torch.bool))[0]
        scene=z[0:1];starts=z[::10];mem=z.new_zeros(1,len(starts),2*D);pred=[]
        for k,st in enumerate(starts):
            mv=pol(torch.zeros(1,device='cuda',dtype=torch.long),scene,mem[:,:k+1])[0,-1];mem[0,k]=torch.cat([st,mv]);pred.append(mv)
        tmp=dest.with_suffix('.part')
        with tmp.open('wb') as f:np.savez(f,z=z.cpu().numpy().astype('float16'),q=q,a=a,anchor=torch.stack(pred).cpu().numpy().astype('float16'))
        tmp.replace(dest)
        if (i+1)%100==0:print('encoded',i+1,len(order),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.root,a.out)
