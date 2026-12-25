"""Pair native multichunk controller outcomes by task, start, and trained seed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from lock import sha


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def unit(row):
    return str(row['suite']),int(row['task']),int(row['init'])


def interval(x):
    return np.quantile(x,[.025,.975]).tolist()


def summarize(values, tasks, seeds, starts, rng):
    """Paired observations have shape [trained seed, task, start]; named tasks carry equal weight."""
    values=np.asarray(values,dtype=float)
    repetitions=4000
    groups=len(tasks);count=len(starts)
    rows=np.arange(groups)[:,None]
    # Shared native-resampling indices preserve all within-initialization model comparisons.
    by_scene=values.mean(axis=0)
    sample=rng.integers(count,size=(repetitions,groups,count))
    fixed=by_scene[rows,sample].mean(axis=(1,2))
    resample_seeds=rng.integers(len(seeds),size=(repetitions,len(seeds)))
    resample_tasks=np.empty((repetitions,groups),dtype=int)
    for suite in sorted({t[0] for t in tasks}):
        indices=np.array([i for i,t in enumerate(tasks) if t[0]==suite])
        resample_tasks[:,indices]=rng.choice(indices,(repetitions,len(indices)))
    variable=np.zeros(repetitions)
    for j in range(len(seeds)):
        v=values[resample_seeds[:,j,None,None],resample_tasks[:,:,None],sample]
        variable+=v.mean(axis=(1,2))/len(seeds)
    return dict(estimate=float(values.mean()),constant_observed_outcome=bool(values.min()==values.max()),
                named_tasks_fixed_weights_95=interval(fixed) if count>1 else None,
                task_and_seed_95=interval(variable) if len(tasks)>1 and len(seeds)>1 else None,
                per_seed={str(s):float(values[i].mean()) for i,s in enumerate(seeds)})


def audit(row,registr,base,images):
    if not isinstance(row['success'],bool):raise ValueError('Expected an actual native boolean success')
    n=int(row['steps']);h=int(row['horizon'])
    if not 0<n<=h:raise ValueError('Invalid native length')
    cuts=np.asarray(row['cut_steps'],dtype=int)
    if len(cuts)!=int(row['planner_calls']) or len(cuts)<1 or cuts[0]!=0 or np.any(np.diff(cuts)<=0) or cuts[-1]>=n:
        raise ValueError(f'Invalid native chunk starts for {unit(row)}')
    lengths=np.diff(np.r_[cuts,n])
    if list(lengths)!=list(row['chunk_lengths']):raise ValueError('Chunk lengths do not reconstruct native trajectory')
    schedule=registr['schedule']
    if schedule=='fixed10' and not np.array_equal(cuts,np.arange(0,n,10)):raise ValueError('Fixed10 does not use the registered clock')
    if schedule=='quota40':
        for t in range(0,n-39,40):
            block=cuts[(cuts>=t)&(cuts<t+40)]
            if len(block)!=4 or block[0]!=t:raise ValueError('Exact four-per-block budget violation')
    if not row.get('start_digest'):raise ValueError('Missing native start evidence')
    if images:
        path=Path(row['trace_path'])
        if not path.is_absolute():path=base/path
        with np.load(path,allow_pickle=False) as z:
            actions=z['action'];frames=z['rgb'];ts=z['frame_steps']
            if actions.shape!=(n,7) or not np.isfinite(actions).all():raise ValueError('Missing actual actions '+str(path))
            if frames.dtype!=np.uint8 or frames.ndim!=4 or frames.shape[-1]!=3 or len(frames)!=len(ts) or ts[0]!=0 or ts[-1]!=n:
                raise ValueError('Missing initial or terminal RGB '+str(path))
            if not np.array_equal(np.flatnonzero(z['chunk_start']),cuts):raise ValueError('Trace disagrees with chunk ledger')


def load(root,manifest,arms,images,namespace="test"):
    native=root/'native'/namespace;cohort=read(manifest);keys=[unit(r) for r in cohort]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicated native initialization')
    bank={};digest_by_key={};device_by_key={}
    for label,families in arms.items():
        bank[label]={}
        for s,name in families.items():
            seed=int(s);registr=json.loads((root/'protocol/locks'/(name+'.json')).read_text())
            if registr['model']!=name or registr['seed']!=seed or sha(manifest) not in registr['manifest_sha256s']:
                raise ValueError('Model/cohort does not match registered deployment')
            base=native/name;table={}
            for p in (base/'rows').glob('*.json'):
                r=json.loads(p.read_text());key=unit(r)
                if key not in keys:continue
                if key in table or int(r['seed'])!=seed or r['model']!=name:raise ValueError('Duplicate/mismatched physical row')
                if r.get('weights_sha256')!=registr['weights_sha256'] or r.get('schedule')!=registr['schedule'] or r.get('token')!=registr['token']:
                    raise ValueError('Outcome differs from sealed controller')
                if bool(r.get('inertia'))!=bool(registr.get('inertia')) or bool(r.get('mask_inertia'))!=bool(registr.get('mask_inertia')):
                    raise ValueError('Mismatch in registered visual channel or mask')
                audit(r,registr,root,images)
                if digest_by_key.setdefault(key,r['start_digest'])!=r['start_digest']:raise ValueError('Point-matched start differs')
                if not r.get('gpu_uuid') or device_by_key.setdefault(key,r['gpu_uuid'])!=r['gpu_uuid']:
                    raise ValueError('Paired native conditions ran on different physical devices')
                table[key]=r
            if set(table)!=set(keys):raise ValueError(f'{name}: {len(table)}/{len(keys)} requested test initials present')
            bank[label][seed]=table
    return bank


def analyze(args,preloaded=None):
    plan=json.loads(args.plan.read_text());bank=preloaded if preloaded is not None else load(args.root,args.manifest,plan['arms'],args.verify_traces,getattr(args,'namespace','test'))
    rows=read(args.manifest);tasks=sorted({unit(r)[:2] for r in rows})
    starts=sorted({unit(r)[2] for r in rows})
    seeds=sorted(set().union(*(set(s) for s in bank.values())))
    shared=set(plan.get('single_physical_checkpoint',[]))
    for name,entries in bank.items():
        if sorted(entries)!=seeds and (name not in shared or len(entries)!=1):raise ValueError('Models have different training seed sets')
    if len(tasks)*len(starts)!=len(rows):raise ValueError('Requested standalone wave must balance tasks and initializations')
    groups={suite:[t for t in tasks if t[0]==suite] for suite in sorted({t[0] for t in tasks})}
    groups['familiar']=[t for t in tasks if t[0]!='10'];groups['heldout']=groups.get('10',[])
    output={}
    for group,ts in groups.items():
        if not ts:continue
        section={'tasks':len(ts),'starts':starts,'trained_seeds':seeds,'arms':{},'contrasts':{}}
        values={}
        for name,entries in bank.items():
            armseeds=sorted(entries)
            flat=[entries[s][(*t,i)] for s in armseeds for t in ts for i in starts]
            y=np.array([r['success'] for r in flat],dtype=int).reshape(len(armseeds),len(ts),len(starts))
            chunks=np.concatenate([r['chunk_lengths'] for r in flat]);vals=section['arms'][name]=summarize(y,ts,armseeds,starts,np.random.default_rng(251225))
            vals.update(successes=int(y.sum()),rollouts=len(flat),unique_initials=len(ts)*len(starts),
                gpu_counts={g:sum(r['gpu_uuid']==g for r in flat) for g in sorted({r['gpu_uuid'] for r in flat})},
                calls=sum(r['planner_calls'] for r in flat),native_steps=sum(r['steps'] for r in flat),
                calls_per_100_steps=100*sum(r['planner_calls'] for r in flat)/sum(r['steps'] for r in flat),
                chunk_length_p10_median_p90=np.quantile(chunks,[.1,.5,.9]).tolist(),
                complete_40_blocks=sum(r['steps']//40 for r in flat),
                final_partial_block_calls=sum(sum(t>=r['steps']//40*40 for t in r['cut_steps']) for r in flat),
                by_task={f'{suite}/{idx}':dict(successes=int(y[:,j].sum()),rollouts=y[:,j].size) for j,(suite,idx) in enumerate(ts)})
            values[name]=np.broadcast_to(y,(len(seeds),len(ts),len(starts))) if name in shared else y
        for name,pair in plan['comparisons'].items():
            a,b=pair;delta=values[a]-values[b]
            summary=summarize(delta,ts,seeds,starts,np.random.default_rng(251225))
            summary.update(wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()))
            section['contrasts'][name]=summary
        output[group]=section
    result=dict(manifest_sha256=sha(args.manifest),plan_sha256=sha(args.plan),groups=output)
    args.out.parent.mkdir(parents=True,exist_ok=True);tmp=args.out.with_suffix('.part')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(args.out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--plan',type=Path,required=True,
        help='JSON arms map label -> {training seed: deployment condition}, comparisons map name -> [A,B]')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--namespace',choices=('test','val'),default='test');p.add_argument('--verify-traces',action='store_true')
    analyze(p.parse_args())
