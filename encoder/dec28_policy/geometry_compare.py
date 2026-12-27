"""Illustrate scaling and causal filtering on the identical recorded DINO episode."""
import json
from pathlib import Path
import numpy as np
from train_actor import ROOT,atomic


def run():
    root=ROOT;spec=json.loads((root/'data/design.json').read_text())['splits']
    example=next(r for r in spec['unseen'] if r['id']==0)
    out=root/'geometry/example.json';asset=json.loads(out.read_text())
    alpha=json.loads(Path('/workspace/aktok/tokenizer5/tok7_lang_fixed10/log.json').read_text())['cfg']['alpha']
    with np.load(root/'data/projections.npz') as proj:
        scales=np.stack([np.linalg.norm(proj['basis0'],axis=0)]+[np.linalg.norm(proj['basis1'],axis=0)]*16)
    for mode in ('unwhitened','ema','inertia_v1c'):
        def read(row):
            with np.load(root/'data/episodes'/row['file']) as r:v=r['inertia' if mode=='inertia_v1c' else 'raw'].astype('float32')
            if mode=='inertia_v1c':return v
            if mode=='unwhitened':return v/scales
            ema=v.copy()
            for t in range(1,len(v)):ema[t]=alpha*v[t]+(1-alpha)*ema[t-1]
            return ema
        train=np.concatenate([read(r)[::15] for r in spec['train'][::9]]);demo=read(example)[:asset['length']]
        def project(ref,x):
            shape=x.shape;m=ref.mean(0);a=ref-m;_,eig=np.linalg.eigh(a.T@a);e=eig[:,::-1][:,:3]
            e*=np.sign(e[np.abs(e).argmax(0),np.arange(3)])
            return (x-m)@e,a@e,float(np.var(a@e,axis=0).sum()/np.var(a,axis=0).sum())
        flat=demo.reshape(len(demo),-1);xyz,_,frac=project(train.reshape(len(train),-1),flat)
        f=demo[:,1:,:].reshape(-1,32);patch,cal,_=project(train[:,1:,:].reshape(-1,32)[::3],f)
        lo,hi=np.percentile(cal,[2,98],axis=0);rgb=np.clip((patch-lo)/(hi-lo),0,1).reshape(len(demo),16,3)
        d=np.diff(flat,axis=0);u=d/np.linalg.norm(d,axis=1,keepdims=True).clip(1e-8)
        angle=np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1)))
        asset['models'][mode]=dict(image=dict(xyz=np.round(xyz,4).tolist(),turn_median=float(np.median(angle)),
             step_median=float(np.median(np.linalg.norm(d,axis=1))),variance=frac),patches=(rgb*255).astype(int).tolist())
    asset['ema_alpha']=alpha;asset['unwhitened']='Divide each source-PCA coordinate by its original basis column length before measuring angles; all retained components and frames are the same.'
    atomic(out,asset)


if __name__=='__main__':run()
