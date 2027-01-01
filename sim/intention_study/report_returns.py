"""Independent paired grading of true native goals, paid actions and post-hoc native grasp events."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from return_protocol import H,SEEDS,write


def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def intervals(flags):
    flags=np.asarray(flags,bool)
    starts=np.flatnonzero(np.diff(np.r_[False,flags,False].astype(int))==1)
    ends=np.flatnonzero(np.diff(np.r_[False,flags,False].astype(int))==-1)
    return list(zip(starts,ends))


def named_events(z):
    targets=z['targets'].astype(int);names=z['objects'].astype(str);grasp=z['grasp'];rise=z['rise']
    assert grasp.shape==rise.shape and len(grasp)==int(z['steps'])+1
    events=[];lift=False;touch=False;released=False;dropped=False
    for i in targets:
        bits=grasp[:,i].astype(bool);elevation=rise[:,i];touch|=bool(bits.any())
        held=[(a,b) for a,b in intervals(bits) if b-a>=3]
        lift|=any(elevation[a:b].max()>=.025 for a,b in held)
        for a,b in held:
            peak=float(elevation[a:b].max())
            for u,v in intervals(~bits[b:]):
                if v-u>=3:
                    released=True
                    if peak>=.025 and peak-float(elevation[b+u:b+v].min())>=.01:
                        dropped=True
        for ri,(start,stop) in enumerate(held):
            if elevation[start:stop].max()<.025:continue
            for a,b in reversed(held[:ri]):
                free=~bits[b:start]
                if not any(v-u>=3 for u,v in intervals(free)):continue
                previous_peak=float(elevation[a:b].max())
                drop=previous_peak-float(elevation[b:start][free].min())
                strict=previous_peak>=.025 and drop>=.01
                events.append(dict(target=names[i],first_hold=int(a),first_release=int(b),next_hold=int(start),
                          next_lift=int(start+np.flatnonzero(elevation[start:stop]>=.025)[0]),drop_m=drop,drop_reacquisition=bool(strict)))
                # An earlier qualifying held segment may identify a measurable fall missed by the latest one.
                if strict:break
    return dict(named=bool(len(targets)),named_grasp=bool(touch),named_lift=bool(lift),reacquired=bool(events),
        measured_release=bool(released),measured_drop=bool(dropped),drop_reacquired=any(ev['drop_reacquisition'] for ev in events),events=events)


def trial(p,case,conditional):
    with np.load(p,allow_pickle=False) as z:
        n=int(z['steps']);a=z['a'];q=z['q'];g=bool(z['goal']);launch=z['launch'].astype(int)
        assert len(a)==n and len(q)==n+1 and np.isfinite(a).all() and np.isfinite(q).all()
        assert g==bool(z['clauses'][-1].all()) and z['id'].item()==case['id']
        assert set(np.unique(a[:,6])).issubset({-1,1})
        if not conditional:
            np.testing.assert_array_equal(launch,np.arange(0,n,10))
        blocks=n//20;phase=launch%20
        for i in range(blocks):
            second=phase[launch//20==i]
            assert len(second)==2 and second[0]==0 and 5<=second[1]<=15
        return dict(id=case['id'],suite=case['suite'],task=case['task'],layout=case['layout'],goal=int(g),
            steps=n,queries=len(launch),complete_blocks=blocks,second_phases=list(map(int,phase[phase!=0])),
            initial=z['start' if conditional else 'initial'].astype(str).tolist(),jaw_reversals=int(np.count_nonzero(a[1:,6]!=a[:-1,6])),
            **named_events(z))


def stats(rows):
    eligible=[r for r in rows if r['named']]
    phases=[p for r in rows for p in r['second_phases']]
    return dict(n=len(rows),goals=sum(r['goal'] for r in rows),queries=sum(r['queries'] for r in rows),
        controls=sum(r['steps'] for r in rows),full_blocks=sum(r['complete_blocks'] for r in rows),
        observed_second_phase_histogram=dict(Counter(phases)),mean_second_phase=float(np.mean(phases)) if phases else None,
        named_target_cases=len(eligible),named_grasps=sum(r['named_grasp'] for r in eligible),
        measured_releases=sum(r['measured_release'] for r in eligible),measured_drops=sum(r['measured_drop'] for r in eligible),
        named_lifts=sum(r['named_lift'] for r in eligible),reacquired=sum(r['reacquired'] for r in eligible),
        reacquired_and_goal=sum(r['reacquired'] and r['goal'] for r in eligible),
        drop_reacquired=sum(r['drop_reacquired'] for r in eligible),
        drop_reacquired_and_goal=sum(r['drop_reacquired'] and r['goal'] for r in eligible))


def paired(left,right):
    assert len(left)==len(right)>0 and all(a['id']==b['id'] for a,b in zip(left,right))
    labels=[(r['suite'],r['task']) for r in left];tasks=sorted(set(labels));ix=np.array([tasks.index(t) for t in labels])
    dv=np.array([r['goal']-s['goal'] for r,s in zip(left,right)],float)
    sums=np.bincount(ix,weights=dv,minlength=len(tasks));sizes=np.bincount(ix,minlength=len(tasks))
    rng=np.random.default_rng(2027010104);resampled=rng.integers(0,len(tasks),(10000,len(tasks)))
    boot=sums[resampled].sum(1)/sizes[resampled].sum(1)
    exact=np.array([a['initial']==b['initial'] for a,b in zip(left,right)])
    return dict(n=len(dv),instructions=len(tasks),left_goals=sum(r['goal'] for r in left),right_goals=sum(r['goal'] for r in right),
        gains=int(np.sum(dv>0)),losses=int(np.sum(dv<0)),effect=float(dv.mean()),task_cluster_ci=np.quantile(boot,[.025,.975]).tolist(),
        per_instruction_delta={f'{s}_{t}':int(sums[j]) for j,(s,t) in enumerate(tasks)},exact_initial=int(exact.sum()),
        exact_initial_left=int(sum(a['goal'] for a,e in zip(left,exact) if e)),exact_initial_right=int(sum(b['goal'] for b,e in zip(right,exact) if e)))


def sources(root,joint):
    result={}
    branches=('signed','direct') if joint else ('pg',)
    for seed in SEEDS:
        for mode in branches:
            sd=root/'training'/(f'{mode}_{seed}' if joint else f's{seed}')
            rs=[load(p) for p in sorted(sd.glob('r??.json'))]
            if len(rs)!=24:continue
            who=[row['result' if joint else 'pg'] for row in rs]
            gs=[v['gradient' if joint else 'grad']['motion'] for v in who]
            stat=dict(rounds=len(rs),native_episodes=sum(r['episodes' if joint else 'sampled_episodes'] for r in who),
                goals=sum(r['source_goals'] for r in who),discordant_pairs=sum(r['discordant'] for r in who),controls=sum(r['steps'] for r in who),
                queries=sum(r['queried' if joint else 'mixer_input_windows'] for r in who),nonzero_mixer_gradient=sum(g>0 for g in gs),
                effective_updates=sum(r['alpha']>0 for r in who),elapsed_seconds=sum(r['seconds'] for r in rs),
                cumulative_motion_parameter_step=sum(r['displacement']['motion'] for r in who),
                first_half_goals=sum(r['source_goals'] for r in who[:12]),second_half_goals=sum(r['source_goals'] for r in who[12:]),
                source_pair_exact=sum(all(v[1:]) for r in who for v in r['initial_equal' if joint else 'start_exact']))
            if joint:
                stat.update(genuine_hazards=sum(r['sampled_hazards'] for r in who),opens=sum(r['sampled_open'] for r in who),
                            continues=sum(r['sampled_continue'] for r in who),positive_hazard_grad_into_mixer=sum(r['hazard_gradient_into_motion']>0 for r in who),
                            token_grad_into_mixer=sum(r['token_gradient_into_motion']>0 for r in who),maximum_score_gradient_discrepancy=max(r['bernoulli_score_derivative_error'] for r in who))
            else:
                stat.update(demo_windows=sum(r['bc']['expert_windows'] for r in rs),demo_updated_steps=sum(r['bc']['alpha']>0 for r in rs),
                            demo_timepoints=sum(r['bc']['expert_windows']*10 for r in rs),max_log_probability_replay_error=max(r['recompute_linf'] for r in who),
                            maximum_score_gradient_discrepancy=max(r['gaussian_gradient_linf'] for r in who))
            by_suite={}
            for r in who:
                for cid, a, b in r['pairs' if joint else 'episode_goals']:
                    bucket=by_suite.setdefault(cid.split('_t')[0],dict(episodes=0, goals=0, discordant_pairs=0))
                    bucket['episodes']+=2;bucket['goals']+=int(a+b);bucket['discordant_pairs']+=int(a!=b)
            stat['source_by_suite']=by_suite
            result[f'{mode}_{seed}']=stat
    return result


def validate_source_layout(base):
    answers={}
    resets={}
    for p in sorted((base/'validation').glob('*.json')):
        row=load(p);paths=list((p.parent/p.stem).glob('*.npz'))
        assert len(paths)==row['n']==18
        goals={};ticks=queries=equal=0
        for path in sorted(paths):
            with np.load(path,allow_pickle=False) as z:
                cid=str(z['id']);assert cid==path.stem and int(z['layout'])==28 and float(z['sigma'])==0.
                goals[cid]=int(z['goal']);ticks+=int(z['steps']);queries+=len(z['launch'])
                signature=z['start'].astype(str).tolist()
                if cid not in resets:resets[cid]=signature
                equal+=signature==resets[cid]
        assert goals==row['cases'] and ticks==row['steps'] and queries==row['queries']
        answers[p.stem]=dict(goals=sum(goals.values()),n=len(goals),steps=ticks,queries=queries,exact_shared_initial=equal)
    assert len(answers)==7
    return answers


def grade(root=H,joint=False):
    base=root/('return_gate' if joint else 'return')
    spec=load(base/'protocol.json')
    cs=spec['enrollment'] if joint else spec['held_primary']+spec['held_secondary']
    arms=spec['arms'] if joint else ['pg','bc','prior']
    all_rows={}
    for seed in SEEDS:
        for arm in arms:
            sub=base/'held'/f's{seed}'/arm if joint else root/'native/trials'/('return_prior' if arm=='prior' else f'return_{arm}_{seed}')
            if joint:
                proof=load(sub/'verified.json');expected=proof['files'];assert proof['producer']==sha(sub.parent/'decision_lock.json')
            else:
                model_path=base/'models'/('return_prior.json' if arm=='prior' else f'return_{arm}_{seed}.json')
                checkpoint=load(model_path)['sha256']
            rr={}
            for c in cs:
                p=sub/(c['id']+'.npz')
                if joint:
                    assert sha(p)==expected[p.name]
                else:
                    record=root/'native/digests'/sub.name/(c['id']+'.json');assert sha(p)==load(record)['sha256']
                    with np.load(p) as inp:assert str(inp['checkpoint'])==checkpoint
                rr[c['id']]=trial(p,c,joint)
            all_rows[seed,arm]=rr
    groups={'all':cs,'held_short':[c for c in cs if c['suite']!='10' and c['task']>=6],'long':[c for c in cs if c['suite']=='10']}
    for suite in sorted({c['suite'] for c in cs}):
        groups['suite_'+suite]=[c for c in cs if c['suite']==suite]
    if not joint:
        groups['reward_held']=spec['held_primary'];groups['reward_seen']=spec['held_secondary']
    result={}
    for name,cases in groups.items():
        ix=[c['id'] for c in cases];per={}
        for seed in SEEDS:
            per[str(seed)]={a:stats([all_rows[seed,a][k] for k in ix]) for a in arms}
        pairs=[('signed_live',v) for v in arms[1:]]+[('direct_live','fixed_trained')] if joint else [('pg','bc'),('pg','prior'),('bc','prior')]
        contrasts={}
        for a,b in pairs:
            lr=[all_rows[s,a][k] for s in SEEDS for k in ix];rr=[all_rows[s,b][k] for s in SEEDS for k in ix]
            contrasts[a+'_minus_'+b]=dict(pooled=paired(lr,rr),per_seed={str(s):paired([all_rows[s,a][k] for k in ix],[all_rows[s,b][k] for k in ix]) for s in SEEDS})
        result[name]=dict(unique_starts=len(ix),fits=per,comparisons=contrasts)
    development=validate_source_layout(base) if not joint else {}
    write(base/'outcomes.json',dict(independent_source_layout=development,registration=sha(base/'protocol.json'),panels=result,source=sources(base,joint),
        cases={f'{s}/{a}':r for (s,a),r in all_rows.items()}))


if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--joint',action='store_true')
    grade(joint=a.parse_args().joint)
