"""Independent accounting from archived complete native trajectories."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

def val(x):return x.item() if x.ndim==0 else x.tolist()
def read_case(f,kind):
    with np.load(f,allow_pickle=False) as z:
        name=lambda clock,joint:clock if kind=='clock' else joint
        cuts=z[name('cuts','launch')].astype(int);act=z[name('action','a')];p=z[name('plans','proposal')]
        idx=np.searchsorted(cuts,np.arange(len(act)),side='right')-1
        assert np.array_equal(act,p[idx,np.arange(len(act))-cuts[idx]]),f
        n=int(z['steps']);assert n==len(act)
        row=dict(suite=str(z['suite']),task=int(z['task']),init=int(z['init']),n=n,calls=len(cuts),solved=int(z['success']),
                  cond=str(z['condition']) if kind=='clock' else 'clean',
                  start=str(z['initial']) if kind=='clock' else z['start'][0].item(),
                  image=str(z['first_digest']) if kind=='clock' else z['start'][1].item())
        row['sensors']=(z['initial_sensors'].tolist() if 'initial_sensors' in z else []) if kind=='clock' else z['start'][1:].tolist()
        if kind=='clock':
            assert z['history'].shape[0]==n+1 and row['solved']==int(z['history'][-1].all())
            row.update(predicates=float(z['history'][-1].mean()),at_reset=bool(z['history'][0].all()),
                       cuts=cuts.tolist(),planner_seconds=float(z['query_seconds'].sum()))
            elapsed=z['clock_seconds']
            if elapsed.size:
                row.update(clock_seconds=elapsed.sum(axis=0).tolist(),decisions=len(elapsed))
            if len(z['decision_ticks']):
                row.update(margin=float(z['margin'].mean()),bend=float(z['turn'].mean()),revision=float(z['previous_token_revision'].mean()))
        else:
            targets=z['terminals'].astype(int);goals=z['clauses'];assert len(goals)==n+1
            row.update(predicates=float(goals[-1].mean()),eligible=bool(len(targets)))
            if len(targets):
                contact=z['finger'][:,targets].any((1,2));grasp=z['grasp'][:,targets].any(1)
                lift=(z['grasp'][:,targets]&(z['rise'][:,targets]>=.025)).any(1)
                row.update(contacts=bool(contact.any()),grasps=bool(grasp.any()),lifts=bool(lift.any()))
                for label,flag in [('grasp',grasp),('lift',lift)]:
                    indices=np.flatnonzero(flag)
                    if len(indices):
                        t0=int(indices[0]);row[label+'_tick']=t0
                        row[label+'_nearest_cut']=int(np.abs(cuts-t0).min())
        two=kind not in ('renewal','strong') and not(kind=='clock' and f.parent.name=='full10')
        if kind in ('renewal','strong'):assert np.all((np.diff(cuts)>=2)&(np.diff(cuts)<=(20 if kind=='strong' else 10)))
        if two:
            for t in range(0,n-11,12):assert sum((cuts>=t)&(cuts<t+12))==2,f
        row['duration']=dict(Counter(int(cuts[j+1]-cuts[j]) for j in range(len(cuts)-1) if kind in ('renewal','strong') or cuts[j]%12==0))
        return row
def key(r):return (r['suite'],r['task'],r['init'],r['cond'])
def groupkey(r):return r['suite']+'/'+str(r['task'])
def paired(ra,rb):
    a={key(r):r for r in ra};b={key(r):r for r in rb};common=sorted(a.keys()&b.keys())
    if not common:return None
    assert all(a[k]['start']==b[k]['start'] and a[k]['image']==b[k]['image'] for k in common)
    diffs=np.array([a[k]['solved']-b[k]['solved'] for k in common])
    groups=defaultdict(list)
    for k,v in zip(common,diffs):groups[k[:2]].append(v)
    matrix=np.array([np.mean(v) for v in groups.values()])
    rng=np.random.default_rng(2718);bootstrap=rng.choice(matrix,(5000,len(matrix)),replace=True).mean(1)
    win=int((diffs==1).sum());lose=int((diffs==-1).sum())
    schedules={}
    if all('cuts' in a[k] and 'cuts' in b[k] for k in common):
        first=[];same=0;different_same_outcome=0
        for k,v in zip(common,diffs):
            length=min(a[k]['n'],b[k]['n'])
            mismatch=[t for t in (set(a[k]['cuts'])^set(b[k]['cuts'])) if t<length]
            if mismatch:
                first.append(min(mismatch));different_same_outcome+=int(v==0)
            else:same+=1
        schedules=dict(identical_to_shorter_end=same,different=len(first),
            different_same_outcome=different_same_outcome,median_first_difference_tick=float(np.median(first)) if first else None)
    return dict(schedules=schedules,n=len(common),w=win,l=lose,t=len(common)-win-lose,a=sum(a[k]['solved'] for k in common),
          b=sum(b[k]['solved'] for k in common),tasks=len(groups),paired_task_mean=float(matrix.mean()),
          task_bootstrap95=np.quantile(bootstrap,[.025,.975]).tolist())
def task_interval(groups):
    ordered=[groups[k] for k in sorted(groups)]
    means=np.array([np.mean(x) for x in ordered]);n=len(ordered)
    draws=np.random.default_rng(27).choice(means,(5000,n)).mean(1)
    monte_carlo=np.quantile(draws,[.025,.975]).tolist()
    if len({len(x) for x in ordered})!=1:
        return dict(task_bootstrap95=monte_carlo,bootstrap_method="5000 task draws")
    # Each task contributes the same number of binary, paired outcomes. Convolving
    # the empirical histogram exactly reproduces sampling n tasks with replacement.
    counts=np.array([sum(x) for x in ordered],dtype=int);base=counts.min()
    pmf=np.bincount(counts-base)/n;distribution=np.ones(1)
    for _ in range(n):
        distribution=np.convolve(distribution,pmf)
    percentiles=np.searchsorted(np.cumsum(distribution),[.025,.975])
    exact=((percentiles+n*base)/(n*len(ordered[0]))).tolist()
    return dict(task_bootstrap95=exact,registered_mc95=monte_carlo,bootstrap_method="exact task resampling distribution")

def multiseed(groups,first,second,keep):
    per_task=defaultdict(list);matches=0;win=lose=solved_a=solved_b=0
    for seed in (11,22,33):
        aa={key(r):r for r in groups.get(first.format(seed=seed),[]) if keep(r)}
        bb={key(r):r for r in groups.get(second.format(seed=seed),[]) if keep(r)}
        for k in sorted(aa.keys()&bb.keys()):
            a=aa[k];b=bb[k];assert a['sensors']==b['sensors']
            d=a['solved']-b['solved'];per_task[k[:2]].append(d);matches+=1;win+=d==1;lose+=d==-1
            solved_a+=a['solved'];solved_b+=b['solved']
    if not matches:return None
    x=np.array([np.mean(v) for v in per_task.values()])
    return dict(n=matches,w=win,l=lose,t=matches-win-lose,a=solved_a,b=solved_b,tasks=len(x),paired_task_mean=float(x.mean()),**task_interval(per_task))

def summarize(rows):
    if not rows:return {}
    duration=Counter()
    for r in rows:duration.update({int(k):v for k,v in r['duration'].items()})
    timing={}
    if all('planner_seconds' in r for r in rows):
        seconds=sum(r['planner_seconds'] for r in rows);nplan=sum(r['calls'] for r in rows)
        timing['planner_ms_per_call']=1000*seconds/nplan
        timing['goal_at_reset']=sum(r['at_reset'] for r in rows)
        nd=sum(r.get('decisions',0) for r in rows)
        if nd:
            times=sum(np.array(r['clock_seconds']) for r in rows if 'clock_seconds' in r)
            timing['clock_ms_per_decision']=(1000*times/nd).tolist()
    return dict(timing=timing,n=len(rows),solves=sum(r['solved'] for r in rows),task_count=len({groupkey(r) for r in rows}),
                calls=sum(r['calls'] for r in rows),controls=sum(r['n'] for r in rows),duration=dict(sorted(duration.items())),
                conditions={s:[sum(r['solved'] for r in rows if r['cond']==s),sum(r['cond']==s for r in rows)] for s in sorted({r['cond'] for r in rows})},
                acquisition={k:sum(int(r.get(k,False)) for r in rows) for k in ('eligible','contacts','grasps','lifts')},
                suites={s:[sum(r['solved'] for r in rows if r['suite']==s),sum(r['suite']==s for r in rows)] for s in sorted({r['suite'] for r in rows})})
def main(root):
    import fcntl
    with (root/'native_score.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return score(root)

def score(root):
    all_results={};cache_file=root/'native_read_cache.json'
    cache=json.loads(cache_file.read_text()) if cache_file.exists() else {}
    def cached(f,kind):
        k=str(f.relative_to(root));st=f.stat();sig=[4,st.st_size,st.st_mtime_ns]
        if k not in cache or cache[k][0]!=sig:cache[k]=[sig,read_case(f,kind)]
        return cache[k][1]
    for dataset,kind,host,sub in [('clock','clock','clock','rollout'),('joint','joint','joint','native'),('replication','clock','clock','replication'),('renewal','renewal','joint','renewal_native'),('strong','strong','joint','strong_native')]:
        directory=root/host/sub;groups={}
        if directory.exists():
            for folder in sorted(directory.iterdir()):
                if folder.is_dir():
                    groups[folder.name]=[cached(f,kind) for f in sorted(folder.glob('*.npz'))]
        summary={name:summarize(v) for name,v in groups.items()};contrasts={}
        if kind=='clock':
            for a,b in [('prefix_turn','fixed_early'),('prefix_turn','fixed_late'),('prefix_turn','yoked_turn'),('prefix_turn','prefix_direct'),('prefix_turn','fixed6'),('prefix_turn','full10'),('causal_turn','causal_direct'),
                        ('physical_turn','physical_direct'),('retrieval_turn','retrieval_direct'),('prefix_turn','blind'),('prefix_turn','geo_flow')]:
                p=paired(groups.get(a,[]),groups.get(b,[]))
                if p:
                    contrasts[a+' vs '+b]=p
                    if dataset=='clock' and a=='prefix_turn' and b in ('prefix_direct','fixed6'):
                        for cond in ('clean','force'):
                            z=paired([r for r in groups[a] if r['cond']==cond],[r for r in groups[b] if r['cond']==cond])
                            if z:contrasts[a+' vs '+b+' · '+cond]=z
        else:
            for repla in (('direct','fixed','duration_draw','integral') if kind=='renewal' else (('direct','fixed','duration_draw','stock') if kind=='strong' else ('direct','fixed','duration_draw','detached_turn'))):
                combined=[]
                for seed in (11,22,33):
                    a=f'turn_{seed}_turn';b=(f'turn_{seed}_duration_draw' if repla=='duration_draw' else f'{repla}_{seed}_{repla}')
                    p=paired(groups.get(a,[]),groups.get(b,[]))
                    if p:contrasts[a+' vs '+b]=p
                    left={key(r):r for r in groups.get(a,[])};right={key(r):r for r in groups.get(b,[])}
                    for k in sorted(left.keys()&right.keys()):combined.append((k[:2],left[k]['solved']-right[k]['solved']))
                if combined:
                    tasks=defaultdict(list)
                    for task,delta in combined:tasks[task].append(delta)
                    x=np.array([np.mean(v) for v in tasks.values()])
                    contrasts['across seeds turn vs '+repla]=dict(n=len(combined),tasks=len(x),paired_task_mean=float(x.mean()),**task_interval(tasks))
        if kind in ('joint','strong','renewal'):
            comparisons=[('turn_{seed}_turn','direct_{seed}_direct','geometric vs direct'),
                         ('turn_{seed}_turn','turn_{seed}_duration_draw','geometric vs own random durations'),
                         ('direct_{seed}_direct','fixed_{seed}_fixed','direct vs fixed'),
                         ('turn_{seed}_turn','fixed_{seed}_fixed','geometric vs fixed')]
            if kind=='joint':
                comparisons.extend([('inertial_turn_{seed}_inertial_turn','turn_{seed}_turn','physical forecast vs geometric'),
                                    ('inertial_turn_{seed}_inertial_turn','inertial_turn_{seed}_duration_draw','physical forecast vs own random durations')])
            if kind=='strong':comparisons.append(('fixed_{seed}_fixed','stock_{seed}_stock','adapted fixed vs original ACT'))
            if kind=='renewal':comparisons.append(('integral_{seed}_integral','direct_{seed}_direct','accumulated turn vs direct'))
            subsets=[('all',lambda r:True),('familiar',lambda r:r['suite']!='10'),('unseen',lambda r:r['suite']=='10')]
            for a,b,label in comparisons:
                for sub,pick in subsets:
                    effect=multiseed(groups,a,b,pick)
                    if effect:contrasts[sub+' · '+label]=effect
        all_results[dataset]=dict(methods=summary,contrasts=contrasts)
    active_root=root/'clock/active_rollout';active_groups={}
    if active_root.exists():
        for folder in sorted(active_root.glob('*/*')):
            if folder.is_dir():active_groups[folder.parent.name+' '+folder.name]=[cached(f,'clock') for f in sorted(folder.glob('*.npz'))]
    contrast={}
    for a,b in [('active prefix_turn','random prefix_turn'),('all prefix_turn','original prefix_turn'),('all prefix_turn','all prefix_direct'),('all prefix_turn','original fixed6')]:
        v=paired(active_groups.get(a,[]),active_groups.get(b,[]))
        if v:contrast[a+' vs '+b]=v
    all_results['active']=dict(methods={k:summarize(v) for k,v in active_groups.items()},contrasts=contrast)
    from calibration_score import calibrated
    all_results.update(calibrated(root,cached,summarize,paired))
    # Both simulators expose the same rotated exterior/wrist arrays and measured robot state.
    # Report any mismatch explicitly instead of pooling starts with different observations.
    rows_by_path={k:v[1] for k,v in cache.items()}
    pi={key(v):v for k,v in rows_by_path.items() if k.startswith(('clock/rollout/full10/','clock/replication/full10/'))}
    cross={}
    for name in all_results['strong']['methods']:
        ours=[v for k,v in rows_by_path.items() if k.startswith('joint/strong_native/'+name+'/')]
        pairs=[(r,pi[key(r)]) for r in ours if key(r) in pi];different=[];a=[];b=[]
        for r,p0 in pairs:
            if len(r['sensors'])!=3 or r['sensors']!=p0['sensors']:
                different.append(key(r));continue
            a.append(dict(r,start=r['sensors'][0],image=r['sensors'][1]));b.append(dict(p0,start=r['sensors'][0],image=r['sensors'][1]))
        if pairs:cross[name]=dict(overlap=len(pairs),mismatches=different,paired=paired(a,b))
    all_results['strong']['released_motor']=cross
    root.mkdir(parents=True,exist_ok=True);p=root/'native_scores.json';tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(all_results,indent=2));tmp.replace(p)
    tmp=cache_file.with_suffix('.part');tmp.write_text(json.dumps(cache,separators=(',',':')));tmp.replace(cache_file)
    print({s:{k:v.get('n',0) for k,v in data['methods'].items()} for s,data in all_results.items()})
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
