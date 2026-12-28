"""Verify every native start/issued control, then compare methods paired by task and initialization."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()


def bootstrap(v,task):
    v=np.asarray(v);task=np.asarray(task);keys=np.unique(task)
    means=np.array([v[task==k].mean() for k in keys])
    sample=np.random.default_rng(92405).integers(len(keys),size=(15000,len(keys)))
    return dict(mean=means.mean(),ci95=np.quantile(means[sample].mean(1),[.025,.975]).tolist(),tasks=len(keys))


def report(root):
    spec=json.loads((root/'live_protocol.json').read_text());locks=json.loads((root/'fit_lock.json').read_text())
    assert locks['protocol']==digest(root/'live_protocol.json') and locks['inputs']==digest(root/'inputs.npz')
    for method,digests in locks['models'].items():
        assert [digest(p) for p in sorted((root/'models'/method).glob('*.pt'))]==digests
    parity=json.loads((root/'parity.json').read_text());assert parity['command_max_abs']<=.0002
    if 'trained_direct' in locks['models'] and 'trained_direct' not in spec['modes']:spec['modes'].append('trained_direct')
    if (root/'utility_fit.json').exists():
        extra=json.loads((root/'utility_fit.json').read_text())
        assert extra['source_labels']==digest(root/'utility_labels.npy') and extra['utility_protocol']==digest(root/'utility_protocol.json')
        for name,hashes in extra['models'].items():
            assert [digest(p) for p in sorted((root/'models'/name).glob('*.pt'))]==hashes
        spec['modes']+=['utility_geometry','utility_direct']
    records=[];files={};items={}
    for c in spec['roster']:
        tag=f"{c['suite']}_t{c['task']:02}_i{c['init']:02}"
        cond='clean' if c['suite']=='10' else 'shift'
        initial=set();frame=set()
        for mode in spec['modes']:
            f=root/'live'/f'{tag}_{cond}_{mode}.npz'
            files[f.name]=digest(f)
            with np.load(f) as z:
                n=int(z['steps']);u=z['action'];q=z['q'];queries=z['cuts'];hist=z['history'];goals=json.loads(str(z['clauses']))
                assert n==len(u)==len(q) and hist.shape==(n+1,len(goals))
                assert bool(z['success'])==bool(hist[-1].all())
                assert np.array_equal(z['action'],z['plans'][np.searchsorted(queries,np.arange(n),side='right')-1,np.arange(n)-queries[np.searchsorted(queries,np.arange(n),side='right')-1]])
                assert np.isfinite(u).all() and np.isfinite(q).all()
                assert len(z['frames'])==len(z['rgb'])==len(z['wrist']) and z['frames'][0]==0 and z['frames'][-1]==n
                assert int(z['init'])==c['init'] and str(z['mode'])==mode
                if cond=='shift':assert int(z['onset'])>=0
                for start in range(0,n-11,12):assert ((queries>=start)&(queries<start+12)).sum()==2
                initial.add(str(z['initial']));frame.add(str(z['frame']))
                available=~hist[0]
                row=dict(case=tag,task=f"{c['suite']}_{c['task']}",instruction=str(z['instruction']),initialization=c['init'],condition=cond,mode=mode,success=int(z['success']),controls=n,calls=len(queries),
                        clauses=len(goals),initial_false=int(available.sum()),achieved_by_end=int(hist[-1,available].sum()),
                        ever_achieved=int(hist[:,available].any(0).sum()),close_ticks=int((u[:,6]>0).sum()),inner_early=int((z['choices']==2).sum()),inner_late=int((z['choices']==10).sum()),decisions=len(z['choices']),archive=f.name)
                records.append(row);items[tag,mode]=row
        assert len(initial)==len(frame)==1,tag
    groups={}
    for condition in ['clean','shift']:
        subset=[r for r in records if r['condition']==condition]
        keys=sorted({r['case'] for r in subset});task=np.array([items[k,'fixed6']['task'] for k in keys])
        data={}
        for m in spec['modes']:
            data[m]={f:np.asarray([items[k,m][f] for k in keys]) for f in ['success','controls','calls','achieved_by_end','initial_false','inner_early','decisions']}
        rows={m:dict(success=int(d['success'].sum()),cases=len(keys),total_calls=int(d['calls'].sum()),mean_controls=float(d['controls'].mean()),
                         achieved_by_end=int(d['achieved_by_end'].sum()),possible_new=int(d['initial_false'].sum()),early=int(d['inner_early'].sum()),decisions=int(d['decisions'].sum())) for m,d in data.items()}
        contrast={}
        for compare in ('ema_geometry','raw_geometry','adaptive_direct','trained_direct','fixed6','geo'):
            a=data['adaptive_geometry'];b=data[compare];mutual=(a['success']==1)&(b['success']==1)
            diff=a['success']-b['success']
            contrast[compare]=dict(paired_delta=bootstrap(diff,task),adaptive_only=int((diff>0).sum()),comparator_only=int((diff<0).sum()),both_success=int(mutual.sum()),
                mean_call_delta_both_success=float(np.mean((a['calls']-b['calls'])[mutual])) if mutual.any() else None,
                mean_control_delta_both_success=float(np.mean((a['controls']-b['controls'])[mutual])) if mutual.any() else None)
        groups[condition]=dict(rows=rows,paired=contrast)
    with (root/'trials.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    (root/'verified.json').write_text(json.dumps(dict(items=len(files),digests=files,motor_parity=parity,fit=digest(root/'fit_lock.json')),indent=2))
    (root/'results.json').write_text(json.dumps(groups,indent=2))
    print([(k,[(a,b['success']) for a,b in v['rows'].items()]) for k,v in groups.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
