"""Replay the same measured endpoints at several frame rates without changing the underlying path."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from arclength import support
from dataset import partition,read_ref,fit_scales,window
from mixer import Mixer,LAGS
from torch.nn import functional as F

def summarize(o):
    out={}
    for method,rows in o.items():
        x=np.asarray(rows,dtype='f')
        out[method]=dict(windows=len(x),mean=x.mean(0).tolist(),
            mean_absolute_change_2x=float(np.abs(x[:,1]-x[:,0]).mean()),
            mean_absolute_change_4x=float(np.abs(x[:,2]-x[:,0]).mean()))
    return out
@torch.no_grad()
def main(root,variant):
    torch.set_num_threads(2);cases=partition(root);fitted=variant!='raw'
    if fitted:
        s=dict(np.load(root/'models/statistics.npz'));m=Mixer(variant)
        r=torch.load(root/'models'/f'{variant}_s11.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(r['state']);m.eval();radius=float(m.arc_radius)
    else:
        refs=[read_ref(root/'reference'/(c['id']+'.npz')) for c in cases['train']]
        s=fit_scales(refs)
        dist=np.concatenate([np.sqrt(np.mean((np.diff(r['z'].astype('f'),axis=0)/s['zsd'])**2,axis=1)) for r in refs])
        radius=3*float(np.median(dist[dist>1e-6]));del refs
    rows=[];overall={'adjacent':[],'arc':[]}
    for case in cases['val']:
        r=read_ref(root/'reference'/(case['id']+'.npz'))
        ticks=np.arange(40,len(r['action']),6)
        if not len(ticks):continue
        windows=list(zip(*(window(r,int(t),s) for t in ticks)))
        x=[torch.as_tensor(np.stack(val),dtype=torch.float32) for val in windows]
        if fitted:z=torch.cat([m.encode(*(v[i:i+12] for v in x))[1] for i in range(0,len(ticks),12)])
        else:z=x[0]
        assert list(LAGS[-9:])==list(range(-8,1));z=z[:,-9:];time=x[2][:,-9:]
        if not torch.all(torch.diff(time)>0):raise ValueError('Repeated frame')
        raw=[];arc=[]
        for stride in [1,2,4]:
            path=z[:,::stride];dt=time[:,::stride]
            d=F.normalize(path.diff(dim=1),dim=-1,eps=1e-6)
            raw.append(.5*(d[:,-1]-d[:,-2]).norm(dim=-1).numpy())
            arc.append(support(path,dt,radius)[1].numpy())
        metrics={'adjacent':np.stack(raw,axis=1),'arc':np.stack(arc,axis=1)}
        for k,v in metrics.items():overall[k].extend(v)
        rows.append(dict(case=case['id'],tasks=case['instruction'],metrics=summarize(metrics)))
    d=dict(variant=variant,radius=radius,summary=summarize(overall),by_case=rows,
        scope='Identical physical endpoints and one encoded observed prefix. Read the same nine native states at strides one, two and four. This isolates geometry estimator sampling sensitivity. A smaller variation alone does not establish better control or differentiability.')
    f=root/f'cadence_{variant}.json';tmp=f.with_suffix('.part');tmp.write_text(json.dumps(d,indent=2));tmp.replace(f)
    print(variant,d['summary'])
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
