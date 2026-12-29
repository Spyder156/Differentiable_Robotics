"""Independently reconstruct each native command, acquisition endpoint and task-cluster contrast."""
from collections import Counter,defaultdict
from itertools import combinations
import argparse,json
from pathlib import Path
import numpy as np
from design import cases,CONDITIONS,SEEDS,STEPS,BATCH,sha,write

def read(p):return json.loads(p.read_text())

def summarize(rows):
    elig=[x for x in rows if x['has_subject']]
    durations=Counter()
    for row in rows:durations.update(row['split_counts'])
    return dict(n=len(rows),success=sum(x['success'] for x in rows),eligible=len(elig),grasp=sum(x['grasp'] for x in elig),
                target_contact=sum(x['contact'] for x in elig),other_lift=sum(x['other_lift'] for x in elig),
                after_target_lift_unfinished=sum(x['lift'] and not x['success'] for x in elig),second_launch_phase=dict(durations),
                lift=sum(x['lift'] for x in elig),held3=sum(x['sustained'] for x in elig),
                steps=sum(x['steps'] for x in rows),plans=sum(x['calls'] for x in rows),candidate_queries=sum(x['candidates'] for x in rows))

def estimate(pairs):
    if not pairs:return None
    groups=defaultdict(list);wins=losses=0
    for (task,seed,a,b) in pairs:
        d=int(a)-int(b);groups[task].append(d);wins+=d>0;losses+=d<0
    sums=np.array([sum(v) for v in groups.values()]);ns=np.array([len(v) for v in groups.values()]);draw=np.random.default_rng(174921).integers(len(ns),size=(10000,len(ns)))
    return dict(n=len(pairs),tasks=len(groups),wins=wins,losses=losses,pp=100*(wins-losses)/len(pairs),
                interval_pp=(100*np.quantile(sums[draw].sum(1)/ns[draw].sum(1),[.025,.975])).tolist())

def check(root,nseeds):
    train=root/'recovery';deploy=root/'policy';rows=[];checks=[];timing=[];raw_hashes={};registered={};filtering={}
    for fold in (0,1):
        f=train/f'fold{fold}';g=deploy/f'fold{fold}';cfg=read(f/'protocol.json')
        assert sha(f/'protocol.json')==sha(g/'protocol.json') and cfg['cases']==cases(fold)
        manifest=f/'data/multichunk/cache/manifest.json';assert sha(manifest)==cfg['manifest']
        fields=read(manifest)['splits'];tasks=set(cfg['source_ids']);held={v['task_index_expected'] for v in cases(fold) if v['exposure']=='unseen'}
        assert len(tasks)==len(held)==15 and not tasks&held
        assert set(r['task'] for p in fields.values() for r in p)==tasks
        filtering[fold]=dict(source_ids=sorted(tasks),held_ids=sorted(held),episodes={k:len(v) for k,v in fields.items()},manifest=sha(manifest))
        for seed in SEEDS[:nseeds]:
            schedules=set();locks={}
            for mode in dict(CONDITIONS):
                lock=f/'locks'/f'{mode}_{seed}.json';val=read(lock);assert sha(lock)==sha(g/'locks'/lock.name)
                weight=f/'models'/f'{mode}_{seed}.pt';assert sha(weight)==val['weight'] and val['protocol']==sha(f/'protocol.json') and val['examples']==STEPS*BATCH
                assert set(val['source_ids'])==tasks
                schedules.add(val['batch_schedule']);locks[mode]=(sha(lock),sha(weight));registered[f'{fold}/{seed}/{mode}']=val
            assert len(schedules)==1
            paths={}
            for mode,rule in CONDITIONS:
                arm=mode.removeprefix('physical_')+'_'+rule
                folder=g/'native'/f'{mode}_{rule}_{seed}';done=read(folder/'complete.json')
                assert len(done['trial_digests'])==30 and (done['lock'],done['weight'])==locks[mode]
                for c in cases(fold):
                    p=folder/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}.npz";dig=sha(p)
                    assert dig==done['trial_digests'][p.name];raw_hashes[str(p.relative_to(root))]=dig
                    with np.load(p) as z:
                        t=np.arange(int(z['steps']));cut=z['launch'];which=np.searchsorted(cut,t,side='right')-1
                        assert z['a'].shape==(len(t),7) and z['q'].shape==(len(t),8) and np.array_equal(z['a'],z['proposal'][which,t-cut[which]])
                        assert all(sum((cut>=k)&(cut<k+12))==2 for k in range(0,len(t)-11,12))
                        if rule=='fixed':assert np.array_equal(cut,np.arange(0,len(t),6))
                        assert (str(z['lock']),str(z['checkpoint']))==locks[mode]
                        assert int(z['task_index'])==c['task_index_expected'] and int(z['fold'])==fold and int(z['fitseed'])==seed
                        target=z['terminals'].astype(int);all_grasp=z['grasp'];all_lift=all_grasp&(z['rise']>=.025);grasp=all_grasp[:,target];lift=all_lift[:,target]
                        other=np.setdiff1d(np.arange(all_grasp.shape[1]),np.union1d(target,z['receivers']))
                        row=dict(**c,fold=fold,seed=seed,arm=arm,has_subject=bool(len(target)),steps=len(t),calls=len(cut),
                                 candidates=len(z['boundary_ticks']),split_counts=dict(Counter(map(int,(cut%12)[cut%12!=0]))),
                                 success=bool(z['success']),grasp=bool(grasp.any()),lift=bool(lift.any()),contact=bool(z['finger'][:,target].any()),other_lift=bool(all_lift[:,other].any()),sustained=bool((lift[2:]&lift[1:-1]&lift[:-2]).any()),
                                 instruction=str(z['task_name']),relpath=str(p.relative_to(root)))
                        rows.append(row);paths[c['suite'],c['task'],arm]=(z['start'],z['a'],z['q'],z['img'],cut)
            for c in cases(fold):
                trip={k[2]:v for k,v in paths.items() if k[:2]==(c['suite'],c['task'])}
                for l,r in combinations(sorted(trip),2):
                    sa,a,q,im,cl=trip[l];sb,b,v,jm,cr=trip[r];n=min(len(a),len(b));diff=np.flatnonzero(np.any(a[:n]!=b[:n],axis=1));prefix=min(n,1+int(diff[0])) if len(diff) else n
                    if {l,r}=={'turn_dynamic','turn_fixed'}:
                        timing_delta=sorted(set(int(x) for x in cl if x<n)^set(int(x) for x in cr if x<n))
                        first_clock=timing_delta[0] if timing_delta else None;first_action=int(diff[0]) if len(diff) else None
                        timing.append(dict(fold=fold,suite=c['suite'],task=c['task'],seed=seed,exposure=c['exposure'],first_different_launch=first_clock,first_different_command=first_action,
                            action_precedes_clock=first_action is not None and (first_clock is None or first_action<first_clock),
                            all_actions_equal=bool(np.array_equal(a,b)),all_launches_equal=bool(np.array_equal(cl,cr))))
                    checks.append(dict(fold=fold,task=c['task'],suite=c['suite'],seed=seed,a=l,b=r,prefix=prefix,
                        start=bool(np.array_equal(sa,sb)),q=bool(np.array_equal(q[:prefix],v[:prefix])),rgb=bool(np.array_equal(im[:prefix],jm[:prefix]))))
    assert set(filtering[0]['source_ids'])==set(filtering[1]['held_ids']) and set(filtering[1]['source_ids'])==set(filtering[0]['held_ids'])
    metrics={};contrasts={};arms=sorted({r['arm'] for r in rows});outcomes={}
    for row in rows:
        key=row['suite'],row['task'],row['seed'],row['arm'],row['exposure'];assert key not in outcomes;outcomes[key]=row
    for s in ['all',*SEEDS[:nseeds]]:
        r=[v for v in rows if s=='all' or v['seed']==s];key=str(s)
        for group in ('unseen','familiar'):
            sub=[v for v in r if v['exposure']==group]
            for suite in ('all','goal','object','spatial'):
                for a in arms:
                    selected=[v for v in sub if v['arm']==a and (suite=='all' or v['suite']==suite)]
                    metrics[f'{key}/{group}/{suite}/{a}']=summarize(selected)
            for a,b in [('turn_dynamic','direct_dynamic'),('turn_dynamic','fixed_fixed'),('turn_dynamic','turn_fixed'),('turn_fixed','fixed_fixed')]:
                for metric in ('success','lift'):
                    vals=[((v['suite'],v['task']),v['seed'],v[metric],outcomes[v['suite'],v['task'],v['seed'],b,group][metric]) for v in sub if v['arm']==a and (metric=='success' or v['has_subject'])]
                    contrasts[f'{key}/{group}/{a}-{b}/{metric}']=estimate(vals)
        for a in arms:
            vals=[((v['suite'],v['task']),v['seed'],v['success'],outcomes[v['suite'],v['task'],v['seed'],a,'unseen']['success']) for v in r if v['arm']==a and v['exposure']=='familiar']
            contrasts[f'{key}/training_exposure/{a}']=estimate(vals)
    bad=[c for c in checks if not(c['start'] and c['q'] and c['rgb'])]
    cross_starts=defaultdict(set)
    for r in rows:
        with np.load(root/r['relpath']) as z:cross_starts[r['suite'],r['task']].add(tuple(z['start']))
    failures=[list(k) for k,v in cross_starts.items() if len(v)!=1]
    receipt=dict(seeds=list(SEEDS[:nseeds]),physical_rollouts=len(rows),matched_raw_digests=len(raw_hashes),cold_models=len(registered),
                 cross_exposure_same_4_part_start=len(cross_starts)-len(failures),cross_exposure_start_mismatches=failures,
                 prefix_comparisons=len(checks),prefix_failures=bad,source_filter=filtering,rates=metrics,contrasts=contrasts,
                 same_weight_timing=dict(pairs=len(timing),different_launches=sum(not r['all_launches_equal'] for r in timing),
                         differing_commands_before_clock=[r for r in timing if r['action_precedes_clock']]))
    dest=root/f'seed_panel_{nseeds}';write(dest/'rows.json',rows);write(dest/'prefixes.json',checks);write(dest/'same_weight_timing.json',timing)
    write(dest/'raw_sha256.json',raw_hashes);write(dest/'scores.json',receipt);write(dest/'training_receipts.json',registered)
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seeds',type=int,choices=(1,2),default=2);args=p.parse_args();out=check(args.root,args.seeds);print(out['physical_rollouts'],len(out['prefix_failures']))
