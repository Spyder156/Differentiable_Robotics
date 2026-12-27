"""Verify all proposed and applied native controls before summarizing held-out outcomes."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT=Path('/media/raghav/HardDrive1/ActionTokenisation/dec28_policy/corrective')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    t=p.with_suffix('.part');t.write_text(json.dumps(x,indent=2));t.replace(p)
def interval(d,keys):
    by=defaultdict(lambda:defaultdict(list))
    for z,k in zip(d,keys):by[k[0]][k[1]].append(z)
    if not d:return None
    rng=np.random.default_rng(8675309);means=[]
    for suite,tasks in sorted(by.items()):
        x=np.asarray([np.mean(v) for _,v in sorted(tasks.items())]);ix=rng.integers(0,len(x),(3000,len(x)));means.append(x[ix].sum(1))
    return (np.quantile(np.sum(means,axis=0)/sum(len(v) for v in by.values()),[.025,.975])).tolist()
def summarize(root):
    reg=json.loads((root/'registration.json').read_text());lock=json.loads((root/'lock.json').read_text());rows={};sensors={};sha=digest(root/'lock.json')
    for k,v in lock['feedback'].items():
        if digest(root/'models'/k)!=v:raise ValueError('Feedback identity changed')
    expected={(tuple(case),seed,mode,stress) for case in reg['cases'] for seed in reg['seeds'] for mode in reg['arms'] for stress in (0,1)}
    for path in sorted((root/'native').glob('*.npz')):
        rr=json.loads((root/'receipts'/path.with_suffix('.json').name).read_text())
        if digest(path)!=rr['sha256'] or path.stat().st_size!=rr['bytes']:raise ValueError('Native archive mismatch')
        with np.load(path,allow_pickle=False) as f:
            case=(str(f['suite']),int(f['task']),int(f['init']));mode=str(f['mode']);seed=int(f['fit_seed']);stress=int(f['stress']);key=(case,seed,mode,stress)
            if key not in expected or key in rows or str(f['lock'])!=sha:raise ValueError('Unexpected case')
            n=int(f['steps']);calls=f['calls'];feed=f['feedback'].astype(int)
            expected_calls=np.arange(0,n,1 if mode=='fresh' else 10)
            expected_feedback=np.flatnonzero(np.arange(n)%10!=0) if mode in ('direct','innovation','zero') else np.array([],int)
            if not np.array_equal(calls,expected_calls) or not np.array_equal(feed,expected_feedback):raise ValueError('Wrong native call budget')
            q=f['q'];cmd=f['proposed'];ap=f['applied'];on=int(f['onset'])
            want=cmd.copy()
            if stress:want[on:on+6,int(f['axis'])]=float(f['override'])
            if not np.array_equal(ap,want) or np.any(~np.isfinite(cmd)) or not np.array_equal(np.unique(np.abs(ap[:,6])),[1.]):raise ValueError('Unexpected actuation')
            if len(q)!=n or len(f['frames'])!=len(f['rgb']) or f['frames'][-1]!=n:raise ValueError('Incomplete camera/sensor record')
            early=min(n,80);xyz=q[:early,:3];path_m=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum())
            behavior=dict(early_controls=early,early_path_m=path_m,early_displacement_m=float(np.linalg.norm(xyz[-1]-xyz[0])),
                positive_gripper_first80=int(np.any(cmd[:early,6]>0)),gripper_switches=int(np.count_nonzero(np.diff(cmd[:,6]))),
                terminal_step_mm=float(1000*np.linalg.norm(np.diff(q[-30:,:3],axis=0),axis=1).mean()))
            rows[key]=dict(behavior=behavior,case=case,seed=seed,mode=mode,stress=stress,success=int(f['success']),steps=n,calls=len(calls),feedback=len(feed),start=[str(f['start']),str(f['camera'])],path=path.name)
            sensors[key]=(q,cmd,ap,on,f['innovation'])
    if set(rows)!=expected:raise ValueError(f'Native study incomplete: {len(rows)} of {len(expected)}')
    for (case,seed,mode,pulse),record in rows.items():
        baseline=sensors[case,seed,'open',pulse]
        other=sensors[case,seed,mode,pulse]
        if not np.array_equal(baseline[1][0],other[1][0]):raise ValueError('Different action at the shared first token')
    replay=[json.loads(p.read_text()) for p in sorted((root/'diagnostics').glob('*.json'))]
    if len(replay)!=18:raise ValueError('Missing object diagnostic replay')
    diagnostic={}
    for mode in ('open','fresh','innovation'):
        checked=[v for v in replay if v['mode']==mode and v['verified']]
        def held(r,typ):
            return any(obj[typ] is not None for obj in r['objects'].values())
        def target(r,typ):
            return any(o in r['goal_objects'] and record[typ] is not None for o,record in r['objects'].items())
        diagnostic[mode]=dict(verified=len(checked),planned=6,goals=sum(r['success'] for r in checked),
            any_grasp=sum(held(r,'first_grasp') for r in checked),any_held_lift=sum(held(r,'first_held_lift') for r in checked),
            target_grasp=sum(target(r,'first_grasp') for r in checked),target_held_lift=sum(target(r,'first_held_lift') for r in checked))
    groups={'familiar':{'spatial','object','goal'},'heldout10':{'10'},'unseen90':{'90'}}
    stats={};effects=[];reactions={}
    for label,suites in groups.items():
        for stress in (0,1):
            for m in reg['arms']:
                sub=[r for (case,s,mode,e),r in rows.items() if case[0] in suites and e==stress and mode==m]
                stats[f'{label}/{stress}/{m}']=dict(goals=sum(r['success'] for r in sub),n=len(sub),plans=sum(r['calls'] for r in sub),commands=sum(r['steps'] for r in sub),
                    feedback=sum(r['feedback'] for r in sub),behavior_mean={k:float(np.mean([r['behavior'][k] for r in sub])) for k in sub[0]['behavior']},by_seed={s:sum(r['success'] for r in sub if r['seed']==s) for s in reg['seeds']})
            for a,b in [('innovation','open'),('innovation','direct'),('innovation','zero'),('innovation','fresh'),('direct','open'),('fresh','open'),('zero','open')]:
                keys=sorted((c,s) for (c,s,m,e) in rows if m==a and e==stress and c[0] in suites)
                dx=[];g=l=0
                for c,s in keys:
                    x,y=rows[c,s,a,stress],rows[c,s,b,stress]
                    if x['start']!=y['start']:raise ValueError('Cross-policy reset mismatch')
                    dx.append(x['success']-y['success'])
                effects.append(dict(group=label,stress=stress,first=a,second=b,n=len(keys),gains=dx.count(1),losses=dx.count(-1),difference=float(np.mean(dx)),interval=interval(dx,[k[0] for k in keys])))
        for m in reg['arms']:
            cases=[(c,s) for c,s,mode,e in rows if e==0 and mode==m and c[0] in suites];pairs=[]
            for c,s in cases:
                clear=rows[c,s,m,0];pert=rows[c,s,m,1];x=sensors[c,s,m,0];y=sensors[c,s,m,1];n=min(len(x[0]),len(y[0]));t=x[3]
                common=min(t,n)
                if clear['start']!=pert['start'] or not np.array_equal(x[1][:common],y[1][:common]) or not np.array_equal(x[0][:min(t+1,n)],y[0][:min(t+1,n)]):raise ValueError('Pulse pair differs before application')
                nxt=t+1 if m=='fresh' else (t//10+1)*10;end=min(n,nxt)
                delta=np.max(abs(x[1][t+1:end]-y[1][t+1:end]),axis=1) if t+1<end else np.array([])
                d=np.flatnonzero(delta>1e-6)
                boundary=(t//10+1)*10
                pose_gap_at_boundary=float(1000*np.linalg.norm(x[0][boundary,:3]-y[0][boundary,:3])) if boundary<n else None
                pairs.append(dict(case=c,seed=s,eligible=bool(len(delta)),pose_gap_mm_at_boundary=pose_gap_at_boundary,first_response=int(d[0])+1 if len(d) else None,max_early_command=float(np.max(delta,initial=0.)),
                    clean=clear['success'],pulse=pert['success']))
            eligible=[v for v in pairs if v['eligible']];active=[v for v in eligible if v['first_response'] is not None]
            gaps=[v['pose_gap_mm_at_boundary'] for v in pairs if v['pose_gap_mm_at_boundary'] is not None]
            reactions[f'{label}/{m}']=dict(n=len(pairs),exact_prefix=len(pairs),eligible=len(eligible),before_next_plan=len(active),
                mean_delay=float(np.mean([v['first_response'] for v in active])) if active else None,mean_peak_command_change=float(np.mean([v['max_early_command'] for v in eligible])) if eligible else None,mean_pose_gap_mm=float(np.mean(gaps)) if gaps else None,pose_gap_pairs=len(gaps),clean=sum(v['clean'] for v in pairs),pulse=sum(v['pulse'] for v in pairs),gains=sum(v['pulse']>v['clean'] for v in pairs),losses=sum(v['pulse']<v['clean'] for v in pairs),rows=pairs)
    return dict(episodes=len(rows),physical_starts=len(reg['cases']),models=reg['seeds'],outcomes=stats,contrasts=effects,reactions=reactions,diagnostic_replays=diagnostic,
        training={p.stem:json.loads(p.read_text()) for p in sorted((root/'models').glob('*.json')) if p.stem.startswith(('innovation_','direct_'))},sensory_knockouts={p.stem:json.loads(p.read_text()) for p in sorted((root/'models').glob('modalities_*.json'))},registration=digest(root/'registration.json'),lock=sha),list(rows.values())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',nargs='?',type=Path,default=OUT);r=p.parse_args().folder
    a,x=summarize(r);save(r/'audit.json',a);save(r/'trials.json',x);print(a['episodes'])
