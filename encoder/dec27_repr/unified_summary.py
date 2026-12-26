"""Report matched information flow, geometry width and dense versus destination controls."""
import argparse,json
from pathlib import Path
import numpy as np


def run(root):
    rng=np.random.default_rng(261228);ix=rng.integers(0,10,(10000,10));out={}
    names=['two_stage_fixed','two_stage_dense','single_fixed','single_dense','teacher_dense','distilled_dense']
    for src in ['raw','inertia']:
        d=root/'unified'/src;arr={}
        for name in names:
            seeds=[]
            for seed in (11,22,33):
                x=np.array(json.loads((d/f'{name}_{seed}.json').read_text())['rows']);seeds.append([x[x[:,1]==t,3:].mean() for t in np.unique(x[:,1])])
            arr[name]=np.mean(seeds,0)
        def stat(a):return dict(mean=a.mean(),interval=np.percentile(a[ix].mean(1),[2.5,97.5]).tolist(),by_task=a.tolist())
        contrasts={}
        for a,b in [('single_fixed','two_stage_fixed'),('single_dense','two_stage_dense'),('two_stage_dense','two_stage_fixed'),('single_dense','single_fixed'),('teacher_dense','single_dense'),('distilled_dense','single_dense'),('distilled_dense','teacher_dense')]:contrasts[a+'_minus_'+b]=stat(arr[a]-arr[b])
        out[src]=dict(scores={k:stat(v) for k,v in arr.items()},contrasts=contrasts)
    (root/'unified/summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

