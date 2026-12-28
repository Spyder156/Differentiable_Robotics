"""Verify the complete demonstration and native panels, preserving task-level pairing."""
import argparse
import json
from pathlib import Path
import numpy as np

SEEDS=(11,22,33)
MODES=('fixed','direct','geometry')

def cluster(values,tasks,seed=42167):
    names=np.unique(tasks)
    means=np.array([values[tasks==t].mean() for t in names]);rng=np.random.default_rng(seed)
    sample=rng.integers(len(names),size=(20000,len(names)))
    return dict(mean=float(means.mean()),interval=np.quantile(means[sample].mean(1),[.025,.975]).tolist(),
                task_means={str(t):float(x) for t,x in zip(names,means)})

def read_offline(root):
    results={};reference=None
    for regime in ('full','quarter'):
        errors={};arms={}
        for kind in MODES:
            panel=[];individual=[];per={}
            for seed in SEEDS:
                path=root/'models'/f'{regime}_{kind}_{seed}.npz';meta=json.loads(path.with_suffix('.json').read_text())
                with np.load(path,allow_pickle=False) as f:
                    idx=f['index']
                    if reference is None:reference=idx
                    if not np.array_equal(reference,idx):raise ValueError('Unpaired windows')
                    if len(set(idx[:,3]))!=379 or len(set(idx[:,2]))!=10:raise ValueError('Partial or wrong transfer roster')
                    if np.any((f['cut']<6)|(f['cut']>18)):raise ValueError('Cut outside allowed range')
                    panel.append(f['error'])
                    individual.append(dict(seed=seed,selected=meta['best'],updates=meta['steps'],mean=float(f['error'].mean()),
                        source_tasks=len(meta['train_tasks']),source_episodes=meta['train_episodes']))
                    for k in ('arm','grip','cut','swapped','identity_fp16','reverse','stale','donor_mm','donor_start_mm','order_distance'):
                        per.setdefault(k,[]).append(f[k])
            errors[kind]=np.stack(panel)
            fields={k:float(np.mean(v)) for k,v in per.items()}
            fields['median_donor_endpoint_mm']=float(np.median(per['donor_mm']))
            fields['median_donor_start_mm']=float(np.median(per['donor_start_mm']))
            fields['identity_float16_max_difference']=float(np.abs(np.asarray(per['identity_fp16'])-np.stack(panel)).max())
            fields['different_from_fixed']=float(np.mean(np.array(per['cut'])!=12))
            fields['swap_minus_identity']=cluster(np.mean(np.array(per['swapped'])-per['identity_fp16'],axis=0),idx[:,2])
            fields['reverse_minus_identity']=cluster(np.mean(np.array(per['reverse'])-per['identity_fp16'],axis=0),idx[:,2])
            # Prespecified reporting of the genuinely close matches as a sensitivity, not a separate primary.
            same=(np.array(per['donor_mm'])[0]<=20)&(np.array(per['donor_start_mm'])[0]<=20)
            fields['within_20mm_start_and_end_windows']=int(same.sum())
            if same.any():
                fields['swap_minus_identity_within_20mm']=float((np.array(per['swapped'])-per['identity_fp16'])[:,same].mean())
            arms[kind]=dict(error=cluster(np.mean(panel,axis=0),idx[:,2]),components=fields,individual=individual)
        results[regime]=dict(arms=arms,comparisons={other:cluster((errors['geometry']-errors[other]).mean(0),idx[:,2]) for other in ('fixed','direct')})
    return dict(windows=len(reference),episodes=len(np.unique(reference[:,3])),tasks=len(np.unique(reference[:,2])),fits=18,results=results)

def read_native(root):
    rows=[];seen={};valid_blocks=0
    for path in sorted((root/'native').glob('*.npz')):
        with np.load(path,allow_pickle=False) as f:
            ids=[str(f[k]) for k in ('suite','task','init','seed','regime','condition')];modes=f['modes'].tolist()
            for mode in modes:
                v=dict(zip(('suite','task','init','seed','regime','condition'),ids));v['mode']=mode
                v['success']=int(f[mode+'_success']);v['steps']=int(f[mode+'_steps']);cuts=f[mode+'_cuts'];v['calls']=len(cuts)
                cmd=f[mode+'_commands'];applied=f[mode+'_applied']
                if len(cmd)!=v['steps'] or not np.isfinite(cmd).all():raise ValueError(path)
                if v['condition']!='pulse' and not np.array_equal(cmd,applied):raise ValueError(('unexpected disturbance',path))
                for t in range(0,v['steps']-23,24):
                    if ((cuts>=t)&(cuts<t+24)).sum()!=2:raise ValueError(('quota',path))
                    valid_blocks+=1
                stamp=(v['suite'],v['task'],v['init'])
                fp=(str(f['initial']),str(f['frame']))
                if stamp in seen and seen[stamp]!=fp:raise ValueError(('reset mismatch',stamp))
                seen[stamp]=fp;rows.append(v)
    if len(rows)!=1440:raise ValueError(('partial native panel',len(rows)))
    results={}
    for regime,cond,start in [('full','clean',None),('quarter','clean',None),('full','pulse',None),('full','token',None),('full','clean','7')]:
        for group in ('source_benchmark','heldout_10'):
            rs=[r for r in rows if r['regime']==regime and r['condition']==cond and ((r['suite']=='10')==(group=='heldout_10')) and (start is None or r['init']==start)]
            kinds=sorted({r['mode'] for r in rs});base={}
            def key(r):return (r['suite'],r['task'],r['init'],r['seed'])
            for k in kinds:
                part=sorted([r for r in rs if r['mode']==k],key=key)
                base[k]=(np.array([r['success'] for r in part]),[key(r) for r in part])
            matched=base['geometry'][1]
            if any(keys!=matched for _,keys in base.values()):raise ValueError(('different test cases',cond))
            ts=np.array([s+'_'+t for s,t,i,seed in matched])
            inst={k:dict(solves=int(v.sum()),n=len(v),calls=sum(r['calls'] for r in rs if r['mode']==k),
                controls=sum(r['steps'] for r in rs if r['mode']==k)) for k,(v,_) in base.items()}
            vs={}
            for k,(v,_) in base.items():
                if k=='geometry':continue
                diff=base['geometry'][0]-v
                vs[k]=dict(**cluster(diff,ts),geometry_only=int((diff>0).sum()),other_only=int((diff<0).sum()))
            label='_'.join([regime,cond,group]+([f'i{start}'] if start is not None else []))
            results[label]=dict(outcomes=inst,comparison=vs)
    return dict(physical_runs=len(rows),verified_blocks=valid_blocks,unique_starts=len(seen),results=results)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--native',action='store_true')
    a=ap.parse_args()
    fn=read_native if a.native else read_offline
    out=a.root/('native_results.json' if a.native else 'offline_results.json')
    tmp=out.with_suffix('.part');tmp.write_text(json.dumps(fn(a.root),indent=2,allow_nan=False));tmp.replace(out)
