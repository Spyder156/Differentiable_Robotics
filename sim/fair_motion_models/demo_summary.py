"""Aggregate demonstrations per task, respecting repeated seeds and calibration episodes."""
import collections,json,sys
from pathlib import Path
import numpy as np
from mirror import BASE,write

H=BASE/'demonstrations'


def summarize_family(modes):
    out={};by={}
    for mode in modes:
        for n in (600,2400,9600):
            paths=[H/f'{mode}_{s}_{n}.json'for s in (11,22,33)]
            if not all(p.exists()for p in paths):continue
            rows=[v for p in paths for v in json.loads(p.read_text())['rows']]
            for split in ('unseen','validation'):
                rr=[v for v in rows if v['split']==split];tasks=sorted({v['task']for v in rr});taskrows={}
                for t in tasks:
                    cases=[v for v in rr if v['task']==t];obj={}
                    for selector in ('own','fixed','same_gaps'):
                        ys=[x[selector]for x in cases];ticks=sum(y['ticks']for y in ys);switches=sum(y['switches']for y in ys)
                        for k in ('arm','jaw','combined'):obj[selector+'_'+k]=sum(y[k]*y['ticks']for y in ys)/ticks
                        obj[selector+'_rate']=sum(y['calls']for y in ys)/ticks;obj[selector+'_switch_coverage']=None if not switches else sum(y['anticipated']for y in ys)/switches
                    obj['oracle_combined']=sum(r['oracle']*r['own']['ticks']for r in cases)/sum(r['own']['ticks']for r in cases);assert obj['own_combined']+1e-7>=obj['oracle_combined']
                    taskrows[t]=obj
                vals={k:np.array([v[k]if v[k]is not None else np.nan for v in taskrows.values()])for k in next(iter(taskrows.values()))}
                key=f'{mode}_{n}_{split}';r=dict(tasks=len(tasks),episodes=len(rr)//3,control_ticks=sum(v['own']['ticks']for v in rr)//3,expert_gripper_switches=sum(v['own']['switches']for v in rr)//3,
                    task_weighted={k:float(np.nanmean(a))if np.any(np.isfinite(a))else None for k,a in vals.items()})
                rng=np.random.default_rng(615);ix=rng.integers(len(tasks),size=(6000,len(tasks)))
                for ref in ('fixed','same_gaps'):
                    delta=vals['own_arm']-vals[ref+'_arm'];r['own_minus_'+ref+'_arm']=dict(mean=float(delta.mean()),task_interval=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist(),lower_error_tasks=int((delta<0).sum()))
                out[key]=r;by[key]=taskrows
    comparisons={}
    for split in ('unseen','validation'):
        for n in (600,2400,9600):
            for a,b in [('turn','direct'),('turn','fixed'),('direct','fixed'),('magnitude','magnitude_stop'),('magnitude','turn')]:
                ka=f'{a}_{n}_{split}';kb=f'{b}_{n}_{split}'
                if ka not in by or kb not in by:continue
                tasks=sorted(by[ka]);d=np.array([by[ka][t]['own_arm']-by[kb][t]['own_arm']for t in tasks]);ix=np.random.default_rng(419).integers(len(d),size=(6000,len(d)))
                comparisons[f'{a}_minus_{b}_{n}_{split}']=dict(mean=float(d.mean()),task_interval=np.percentile(d[ix].mean(1),[2.5,97.5]).tolist(),lower_error_tasks=int((d<0).sum()),tasks=len(d))
    interactions = {}
    for split in ('unseen', 'validation'):
        for n in (600, 2400, 9600):
            names = [f'{mode}_{n}_{split}' for mode in ('magnitude', 'magnitude_stop')]
            if not all(name in by for name in names):
                continue
            credited, stopped = (by[name] for name in names)
            tasks = sorted(credited)
            assert tasks == sorted(stopped)
            difference = np.array([
                (credited[t]['own_arm'] - credited[t]['same_gaps_arm']) -
                (stopped[t]['own_arm'] - stopped[t]['same_gaps_arm'])
                for t in tasks
            ])
            draw = np.random.default_rng(6584).integers(len(tasks),size=(10000,len(tasks)))
            interactions[f'{n}_{split}'] = dict(
                effect=float(difference.mean()),
                definition='(Credited own minus its interval permutation) minus (stopped own minus its interval permutation); expert arm MAE, lower favors credited timing.',
                task_interval=np.quantile(difference[draw].mean(axis=1),[.025,.975]).tolist(),
                lower_instructions=int((difference<0).sum()),
                by_task={str(t):float(v) for t,v in zip(tasks,difference)}
            )
    return dict(arms=out,paired=comparisons,task_detail=by,placement_interaction=interactions)

if __name__=='__main__':
    r=summarize_family(('fixed','turn','direct','conventional','magnitude','magnitude_stop'));write(H/'summary.json',(json.dumps(r,allow_nan=False,indent=2)+'\n').encode())
