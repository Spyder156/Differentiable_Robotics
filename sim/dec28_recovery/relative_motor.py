"""Distill native servo primitives in a small learned object-relative dictionary."""
from pathlib import Path
import sys,json
import numpy as np
def basis(dec,start,target,plate):
    target=np.r_[target,plate[2]]
    return np.stack([target,plate,dec[:3],start])
class RelativeMotor:
    def __init__(self,path):
        with np.load(path)as f:self.w={k:f[k].copy() for k in f}
    def reset(self,dec,plate,target,retry):
        self.decision=dec.copy();self.plate=plate.copy();self.target=target.copy();self.branch=int(retry);self.phase=-1
        self.duration=int(self.w['cuts'+str(self.branch)][-1])
    def step(self,q,prev,t):
        ph=int(np.searchsorted(self.w['cuts'+str(self.branch)],t,side='right'));k=f'{self.branch}_{ph}'
        if ph!=self.phase:self.start=q[:3].copy();self.phase=ph
        ref=basis(self.decision,self.start,self.target,self.plate)[self.w['base'+k],np.arange(3)]+self.w['offset'+k]
        return np.r_[np.clip((ref-q[:3])*self.w['gain'],-1,1),self.w['other'+k]].astype('f')
def fit(root):
    w={};demo=[np.load(p)for p in sorted((root/'demos/train').glob('*.npz'))]
    prior=np.load(root/'source/affine.npz');w['gain']=prior['gain']
    for br in [0,1]:
        ds=[d for d in demo if int(d['success']) and int(d['replan'])==br];ends=prior['cuts'+str(br)];w['cuts'+str(br)]=ends
        for ph,(l,r) in enumerate(zip(np.r_[0,ends[:-1]],ends)):
            k=f'{br}_{ph}';est=[];base=[]
            for d in ds:
                q=d['q'][l:r,:3];a=d['action'][l:r,:3];ref=q+a/w['gain']
                est.append([np.median(ref[np.abs(a[:,j])<.995,j]) if np.min(np.abs(a[:,j]))<.995 else np.nan for j in range(3)])
                base.append(basis(d['decision_q'],q[0],d['target_xy'],d['plate']))
            diff=np.asarray(est)[:,None,:]-np.array(base);offset=np.nanmedian(diff,axis=0)
            loss=np.nanmean(np.abs(diff-offset),axis=0)
            xy=int(np.argmin(loss[:,:2].mean(1)));z=int(np.argmin(loss[:,2]))
            pick=np.array([xy,xy,z]);w['base'+k]=pick;w['offset'+k]=offset[pick,np.arange(3)];w['other'+k]=prior['other'+k]
    np.savez(root/'relative.npz',**w)
    model=RelativeMotor(root/'relative.npz');errors=[]
    for p in sorted((root/'demos/validation').glob('*.npz')):
        with np.load(p)as d:
            if not int(d['success']):continue
            model.reset(d['decision_q'],d['plate'],d['target_xy'],int(d['replan']))
            errors.append(np.abs(np.array([model.step(q,a,i)for i,(q,a)in enumerate(zip(d['q'],d['prev']))])-d['action']))
    e=np.concatenate(errors);(root/'relative.json').write_text(json.dumps(dict(val_n=len(e),axis_mae=e.mean(0).tolist(),decoded_sources={k:v.tolist()for k,v in w.items()if k.startswith('base')}),indent=2))
if __name__=='__main__':fit(Path(sys.argv[1]))
