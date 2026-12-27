"""Task-paired intervals for metric transplants, real-pixel learning, and composed action plans."""
import argparse,json
from pathlib import Path
import numpy as np


def stats(x):
    x=np.asarray(x);rng=np.random.default_rng(490177);boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return dict(mean=x.mean(0).tolist(),interval=np.percentile(boot,[2.5,97.5],axis=0).tolist(),n_tasks=len(x))


def group(rows,keys):
    tasks=sorted({r['task'] for r in rows});return np.array([np.mean([[r[k] for k in keys] for r in rows if r['task']==t],axis=0) for t in tasks])


def run(root):
    summary={}
    source=root/'coordinate_world/goals.json'
    if source.exists():
        domains={}
        for panel,methods in json.loads(source.read_text())['results'].items():
            summary_result={};vectors={}
            for source in ['inertia','raw']:
                for tx in ['white','weighted','native']:
                    for dx in ['white','native']:
                        k=f'{source}_{tx}_{dx}'
                        v=np.stack([group(methods[f'{source}_{tx}_{s}'][dx],['correct','eef_mm','jaw_mm','within']) for s in [11,22,33]])
                        vectors[k]=v.mean(0);summary_result[k]=dict(**stats(v.mean(0)),seed_macro=v.mean(1).tolist())
                for tx in ['white','weighted','native']:
                    a=f'{source}_{tx}_native';b=f'{source}_{tx}_white';summary_result[a+' minus '+b]=stats(vectors[a]-vectors[b])
                for tx in ['weighted','native']:
                    a=f'{source}_{tx}_native';b=f'{source}_white_white';summary_result[a+' minus '+b]=stats(vectors[a]-vectors[b])
            domains[panel]=summary_result
        summary['coordinate_world']=domains
    source=root/'composition/results.json'
    if source.exists():
        d=json.loads(source.read_text())['results'];result={}
        for condition in ['distinct_commands','order_observable','repeated']:
            vs={};random=None;table={}
            for model in ['demo_only','factual','unpaired','paired']:
                copies=[]
                for s in [11,22,33]:
                    rows=d[f'{model}_{s}'];tasks=sorted({r['task'] for r in rows});g=[];randomv=[]
                    for t in tasks:
                        keep=[r[condition] for r in rows if r['task']==t and r[condition]['n']>0]
                        if not keep:continue
                        g.append(np.mean([r['model'] for r in keep],0));randomv.append(np.mean([r['random'] for r in keep],0))
                    copies.append(g);random=np.array(randomv)
                vs[model]=np.mean(copies,0);table[model]=stats(vs[model])
            table['uniform random']=stats(random)
            for model in ['factual','unpaired','paired']:
                for ref in ['demo_only','unpaired']:
                    if model!=ref:table[model+' minus '+ref]=stats(vs[model]-vs[ref])
            result[condition]=table
        summary['composition']=result
    pixel=root/'pixel/holdout'
    if pixel.exists():
        rows={};vec={}
        for mode in ['lastblock','frozen']:
            for name in ['prediction','straight']:
                key=mode+'_'+name;files=[pixel/f'{key}_{s}.json' for s in [11,22,33]]
                if not all(f.exists() for f in files):continue
                v=np.array([json.loads(f.read_text())['task_means'] for f in files]);vec[key]=v.mean(0);rows[key]=dict(**stats(v.mean(0)),seed_macro=v.mean(1).tolist())
        for a,b in [('lastblock_straight','lastblock_prediction'),('lastblock_straight','frozen_straight'),('lastblock_prediction','frozen_prediction'),('frozen_straight','frozen_prediction')]:
            if a in vec and b in vec:rows[a+' minus '+b]=stats(vec[a]-vec[b])
        summary['pixel_holdout']=rows
    (root/'secondary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

