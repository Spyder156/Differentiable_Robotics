"""Distinguish original camera geometry from PCA truncation and whitening geometry."""
import argparse,json
from pathlib import Path
import numpy as np


def describe(x):
    x=x.astype('float32');v=np.diff(x.reshape(len(x),-1),axis=0)
    num=(v[1:]*v[:-1]).sum(1);den=np.linalg.norm(v[1:],axis=1)*np.linalg.norm(v[:-1],axis=1)
    cs=(num/np.maximum(den,1e-10)).clip(-1,1)
    return [float(np.mean(1-cs)),float(np.median(np.degrees(np.arccos(cs)))),float(np.mean(np.linalg.norm(v,axis=1)))]


def run(out,data,home):
    split=json.loads((data/'design.json').read_text())['splits']['unseen']
    with np.load(data/'projections.npz') as f:norms=[np.linalg.norm(f[f'basis{i}'],axis=0) for i in range(4)]
    rows=[]
    for r in split:
        with np.load(home/'frozen_feats'/r['file']) as d,np.load(home/'encoder_v1c/features_all'/r['file']) as i,np.load(data/'episodes'/r['file']) as c:
            raw=np.concatenate([d['cls'],d['grid'].reshape(len(d['cls']),-1)],1);inertia=i['trained'];record=dict(id=r['id'],task=r['task'],methods={})
            for j,(name,full,cls_dim) in enumerate([('raw',raw,768),('inertia',inertia,256)]):
                w=c[name].astype('float32');un=w.copy();un[:,0]/=norms[2*j];un[:,1:]/=norms[2*j+1]
                for kind,x in [('full_space',full),('original_scene',full[:,:cls_dim]),('reduced_unwhitened_scene',un[:,0]),('reduced_whitened_scene',w[:,0]),('reduced_unwhitened_all',un),('reduced_whitened_all',w)]:
                    record['methods'][name+'_'+kind]=describe(x)
        rows.append(record)
    tasks=np.array([r['task'] for r in rows]);summary={}
    for key in rows[0]['methods']:
        x=np.array([r['methods'][key] for r in rows]);means=np.stack([x[tasks==t].mean(0) for t in np.unique(tasks)])
        summary[key]=dict(macro=means.mean(0).tolist(),task_means=means.tolist())
    out.write_text(json.dumps(dict(episodes=len(rows),tasks=sorted(set(tasks.tolist())),columns=['mean signed turn loss','median bend angle (deg), episode then task','mean L2 step'],description='Original visual coordinates and exact source-PCA coordinates before and after whitening. Every alternative uses the same cameras, outcomes and timestamps. This concerns the metric supplied to the policy, independent of any camera weight update.',summary=summary,episodes_table=rows),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('data',type=Path);p.add_argument('home',type=Path);a=p.parse_args();run(a.out,a.data,a.home)

