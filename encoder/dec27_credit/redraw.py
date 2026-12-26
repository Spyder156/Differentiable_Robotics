"""Cross-evaluate the frozen native reward clocks against independent replacement-plan draws."""
import argparse
import json
from pathlib import Path
import numpy as np


def pack(root,out):
    spec=json.loads((root/'registration.json').read_text());rows=[]
    for row in spec['test']:
        name=row['name']
        with np.load(root/'windows'/(name+'.npz')) as w:
            hist=np.concatenate([w['z'],w['q'],w['prev']],axis=1)[6:22]
            if hist.shape!=(16,271):raise ValueError('Unexpected causal history')
        for draw in [1,2]:
            with np.load(root/'test_draws'/f'{name}_{draw}.npz') as d:
                rows.append(dict(history=hist,plan=d['plans'][0],cost=d['cost'],draw=draw,
                                 task=row['task'],name=name))
    np.savez_compressed(out,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def evaluate(root,pack_path):
    from clock import Clock
    import torch
    torch.set_num_threads(1)
    with torch.inference_mode(),np.load(pack_path) as data:
        x=torch.tensor(data['history']).float();p=torch.tensor(data['plan']).float()
        rows={};per={}
        for f in sorted(root.glob('*.pt')):
            c=torch.load(f,weights_only=True)
            m=Clock(c['mode'],c['plan']).eval()
            xx=((x-c['mean'])/c['std']).clamp(-6,6);pp=((p-c['pm'])/c['ps']).clamp(-6,6)
            seq=[]
            for w in c['weights']:
                m.load_state_dict(w);seq.append(m(xx,pp))
            early=torch.stack(seq).mean(0).numpy()>c['threshold']
            rows[f.stem]=np.where(early,0,4)
        rows['fixed8']=np.repeat(2,len(x));rows['always6']=np.repeat(0,len(x));rows['always10']=np.repeat(4,len(x))
        cost=data['cost'];tasks=data['task'];idx=np.arange(len(cost))
        for k,cut in rows.items():
            err=cost[idx,cut];d=err-cost[:,2]
            diffs=[d[tasks==t].mean() for t in np.unique(tasks)]
            interval=np.quantile(np.random.default_rng(2713).choice(diffs,(10000,len(diffs))).mean(1),[.025,.975])
            per[k]=dict(task_macro_mae=float(np.mean([err[tasks==t].mean() for t in np.unique(tasks)])),
                        minus_fixed_task_interval=interval.tolist(),early_fraction=float((cut==0).mean()))
        result=dict(windows=len(set(data['name'])),draws_per_window=2,tasks=len(np.unique(tasks)),scores=per)
        (root/'redraw.json').write_text(json.dumps(result,indent=2));print({k:v['task_macro_mae'] for k,v in per.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('op',choices=['pack','evaluate']);p.add_argument('root',type=Path);p.add_argument('data',type=Path)
    a=p.parse_args();(pack if a.op=='pack' else evaluate)(a.root,a.data)
