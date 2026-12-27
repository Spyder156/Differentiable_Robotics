"""Project actual encoder and causal actor trajectories using PCA fit on training examples only."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from policy import Actor
from train_actor import ROOT,language,atomic


def run(root):
    split=json.loads((root/'data/design.json').read_text())['splits']
    row=next(r for r in split['unseen'] if r['id']==0);names=json.loads((root/'data/tasks.json').read_text())
    views={}
    for variant in ('dino','predictive','straight'):
        model=Actor().cuda().eval()
        model.load_state_dict(torch.load(root/'models'/f'{variant}_11.pt',weights_only=True))
        lang=language(root)
        @torch.inference_mode()
        def sample(row,sub):
            with np.load(root/'data/episodes'/row['file']) as f:
                q=f['q'].astype('float32');prev=np.concatenate([np.zeros((1,7),'float32'),f['a'][:-1].astype('float32')])
                if variant=='dino':x=f['raw'][sub].astype('float32')
                else:
                    with np.load(root/'data'/variant/row['file']) as v:x=v['v'][sub].astype('float32')
            v=torch.as_tensor(x,device='cuda');q=torch.as_tensor(q[sub],device='cuda');p=torch.as_tensor(prev[sub],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=model.observe(v[None],q[None],p[None],lang[row['task']:row['task']+1])
            return x.reshape(len(x),-1),h[0].float().cpu().numpy(),x[:,1:,:]
        bands=[sample(r,slice(None,None,15)) for r in split['train'][::9]]
        current=sample(row,slice(0,210));out={}
        for i,label in enumerate(('image','mixed','patches')):
            xyz=current[i]
            if label=='patches':
                train=np.concatenate([b[i].reshape(-1,32)[::3] for b in bands]);flat=xyz.reshape(-1,32)
            else:train=np.concatenate([b[i] for b in bands]);flat=xyz
            mean=train.mean(0);centered=train-mean;_,eig=np.linalg.eigh(centered.T@centered)
            vectors=eig[:,::-1][:,:3];project=(flat-mean)@vectors
            for j in range(3):
                if vectors[np.argmax(abs(vectors[:,j])),j]<0:project[:,j]*=-1;vectors[:,j]*=-1
            if label=='patches':
                cal=(train-mean)@vectors;lo,hi=np.percentile(cal,[2,98],axis=0);rgb=np.clip((project-lo)/(hi-lo),0,1)
                out[label]=(rgb.reshape(len(xyz),16,3)*255).astype(int).tolist()
            else:
                full=np.linalg.norm((flat-mean),axis=1);d=np.diff(xyz,axis=0);u=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-8)
                angle=np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1)))
                out[label]=dict(xyz=np.round(project,4).tolist(),turn_median=float(np.median(angle)),
                    step_median=float(np.median(np.linalg.norm(d,axis=1))),variance=float(np.var(centered@vectors,axis=0).sum()/np.var(centered,axis=0).sum()))
        views[variant]=out
    root.joinpath('geometry').mkdir(exist_ok=True)
    atomic(root/'geometry'/'example.json',dict(episode=0,task=row['task'],instruction=names[str(row['task'])],length=210,models=views,
        reference='1 in 9 source-training episodes; every fifteenth control. Per representation, axes computed independently from the training assets. Same held-out episode and ticks in every view.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,default=ROOT,nargs='?');run(p.parse_args().root)
