"""Check real decoder use and paired physical outcomes under the registered native clocks."""
import argparse
import json
from pathlib import Path
import numpy as np
from protocol import sha,write


def contrast(a,b,tasks):
    a=np.asarray(a,'i');b=np.asarray(b,'i');t=np.asarray(tasks);unique=sorted(set(t));d=a-b
    if not len(a):return None
    totals=np.array([d[t==k].sum() for k in unique]);sizes=np.array([(t==k).sum() for k in unique])
    take=np.random.default_rng(301229).integers(len(unique),size=(20000,len(unique)))
    return dict(n=len(a),instructions=len(unique),a=int(a.sum()),b=int(b.sum()),gains=int((d>0).sum()),losses=int((d<0).sum()),
                points=float(d.mean()*100),task_cluster_95=np.quantile(100*totals[take].sum(1)/sizes[take].sum(1),[.025,.975]).tolist())


def trial(p,tag,lock,case,weight):
    with np.load(p) as z:
        n=int(z['steps']);launch=z['launch'].astype('i');actions=z['a'];plans=z['proposal'];u=z['utility'].astype('d')
        assert str(z['tag'])==tag and str(z['id'])==case['id'] and str(z['lock'])==lock and str(z['weight_sha256'])==weight
        assert (str(z['suite']),int(z['task']),int(z['init']))==(case['suite'],case['task'],case['init'])
        assert n==len(actions)==len(z['front'])==len(z['wrist'])==len(z['q'])==len(z['age']) and z['front'].shape[1:]==(17,32)
        j=np.searchsorted(launch,np.arange(n),side='right')-1;age=np.arange(n)-launch[j]
        assert np.array_equal(z['prev'][1:],actions[:-1]) and np.array_equal(z['prev'][0],np.zeros(7))
        assert np.array_equal(age,z['age']) and np.array_equal(actions,plans[j,age])
        fixed=tag.removeprefix('mature_').startswith('fixed_') or tag.endswith('_at10') or tag.endswith('_fixed10') or tag=='constant6_11';fixed_phase=6 if tag=='constant6_11' else 10;second=[];eligible=0
        for t in range(0,n,20):
            loc=launch[(launch>=t)&(launch<t+20)]-t
            assert loc[0]==0 and len(loc)<=2
            if t+15<n:assert len(loc)==2
            if len(loc)==2:
                second.append(int(loc[1]));assert 5<=loc[1]<=15
                if fixed:assert loc[1]==fixed_phase
                if not fixed:
                    assert np.all(u[t+5:t+loc[1]]<=0) and (loc[1]==15 or u[t+loc[1]]>0)
            elif not fixed:assert np.all(u[t+5:min(t+15,n)]<=0)
            scan_end=loc[1]+1 if len(loc)==2 else min(16,n-t)
            tested=u[t+5:t+scan_end];assert np.isfinite(tested).all()
            eligible+=len(tested)
        full=n//20;tail=int(np.sum(launch>=full*20));assert len(launch)==full*2+tail and int(np.isfinite(u).sum())==eligible
        return dict(id=case['id'],task=case['suite']+'_'+str(case['task']),suite=case['suite'],init=case['init'],exposure=case['exposure'],
                    goal=int(z['success']),controls=n,queries=len(launch),full_blocks=full,partial_controls=n%20,partial_queries=tail,
                    second=second,gate_decisions=eligible,start=z['start'].tolist(),source_sha=sha(p))


def totals(rows):
    n=len(rows);k=sum(x['queries'] for x in rows);t=sum(x['controls'] for x in rows)
    sep=[q for r in rows for q in r['second']]
    return dict(n=n,solved=sum(r['goal'] for r in rows),controls=t,nominal_queries=k,queries_per_100_controls=k*100/t,
                complete_20_blocks=sum(r['full_blocks'] for r in rows),queries_in_complete_blocks=2*sum(r['full_blocks'] for r in rows),
                tail_controls=sum(r['partial_controls'] for r in rows),tail_queries=sum(r['partial_queries'] for r in rows),
                evaluated_clock_opportunities=sum(r['gate_decisions'] for r in rows),median_second=float(np.median(sep)) if sep else None,
                split_histogram={str(i):sep.count(i) for i in range(5,16)})


def probe_prefix(pa,pb):
    with np.load(pa) as a,np.load(pb) as b:
        n=min(len(a['a']),len(b['a']));la=set(a['launch'].tolist());lb=set(b['launch'].tolist())
        f=next((i for i in range(n) if (i in la)!=(i in lb)),n)
        return dict(controls_before_first_clock_disagreement=f,prefix_command_differences=int(np.any(a['a'][:f]!=b['a'][:f],axis=1).sum()),
                    matching_endpoints=int(a['success'])==int(b['success']),differing_command_frames=int(np.any(a['a'][:n]!=b['a'][:n],axis=1).sum()),
                    exterior_differences_before_cut=int((a['img'][:f]!=b['img'][:f]).sum()),
                    wrist_differences_before_cut=int((a['wrist_img'][:f]!=b['wrist_img'][:f]).sum()))


def check(credit,native,models,output='target_audit.json'):
    release=json.loads((credit/'primary/models/decision_lock.json').read_text())
    source=json.loads((credit/'primary/source.json').read_text())['rows'];source_ids={(r['suite'],r['task'],r['init']) for r in source}
    spec=json.loads((native/'protocol.json').read_text());roster=spec['cases'];ids={r['id']:r for r in roster}
    assert not {(r['suite'],r['task'],r['init']) for r in roster}&source_ids
    ledgers={};from_cache=credit/'target_cache.json';cache=json.loads(from_cache.read_text()) if from_cache.exists() else {}
    methods=[d.name for d in sorted((native/'trials').glob('*')) if d.is_dir()]
    for tag in methods:
        if tag.startswith('strong_'):continue
        receipts = sorted(native.glob('locks*/'+tag+'.json'))
        accepted = {sha(f):json.loads(f.read_text()) for f in receipts}
        if not accepted:continue
        base=tag.removesuffix('_at10');actual=models/(base+'.pt')
        if tag=='constant6_11':actual=models/'fixed_11.pt'
        if base.startswith('mature_'):actual=models.parent/'mature/models'/(base.removeprefix('mature_')+'.pt')
        weights = {v['training']['sha256'] for v in accepted.values()}
        assert len(weights)==1 and all(v['protocol']==sha(native/'protocol.json') for v in accepted.values())
        weight=next(iter(weights))
        if actual.is_file():assert sha(actual)==weight
        if tag in ('reward_fixed_direct_11','reward_fixed_turn_11'):assert release['sha256'][tag+'.pt']==weight
        records={}
        for p in sorted((native/'trials'/tag).glob('*.npz')):
            key=str(p);stat=p.stat();prior=cache.get(key)
            if prior and prior[0][:2]==[stat.st_size,stat.st_mtime_ns] and prior[0][2] in accepted:
                records[p.stem]=prior[1];continue
            with np.load(p) as z:lock=str(z['lock'])
            assert lock in accepted,(tag,p.stem,lock,'No pre-issued matching runtime receipt')
            sig=[stat.st_size,stat.st_mtime_ns,lock];cache[key]=[sig,trial(p,tag,lock,ids[p.stem],weight)]
            records[p.stem]=cache[key][1]
        if records:ledgers[tag]=records
    write(from_cache,cache)
    groups={}
    families={'primary':['fixed_11','direct_11','turn_11'],'native_reward':['fixed_11','reward_fixed_direct_11','reward_fixed_turn_11'],
              'forced_full_native_reward':['fixed_11','reward_final100_direct_11','reward_final100_turn_11'],
              'longer_training':['mature_fixed_11','mature_direct_11','mature_turn_11']}
    families['matched_cadence']=['fixed_11','constant6_11','reward_fixed_direct_11','reward_fixed_turn_11']
    for mode in ('turn','direct'):
        families['own_return_'+mode]=[mode+'_11','reward_own_'+mode+'_11']
        families['training_exposure_'+mode]=[mode+'_11','mature_'+mode+'_11']
    families['training_exposure_fixed']=['fixed_11','mature_fixed_11']
    additional=[k for k in ledgers if k.endswith('_at10')]
    for k in additional:families['same_motor_'+k]=[k,k.removesuffix('_at10')]
    for name,tags in families.items():
        if not all(t in ledgers for t in tags):continue
        for wave,wrows in [('wave8',roster[:8]),('layout12',roster[:40]),('both_layouts',roster)]:
            selected=[r['id'] for r in wrows]
            if not all(all(i in ledgers[t] for i in selected) for t in tags):continue
            groups[name+'/'+wave]={}
            for group in ('all','familiar','withheld_long'):
                cases=[i for i in selected if group=='all' or ids[i]['exposure']==group]
                group_summ={tag:totals([ledgers[tag][i] for i in cases]) for tag in tags}
                paired={}
                for j,a in enumerate(tags):
                    for b in tags[:j]:
                        aa=ledgers[a];bb=ledgers[b]
                        v=contrast([aa[i]['goal'] for i in cases],[bb[i]['goal'] for i in cases],[aa[i]['task'] for i in cases])
                        v['identical_reset_components']=[sum(aa[i]['start'][k]==bb[i]['start'][k] for i in cases) for k in range(4)]
                        if name in ('native_reward','forced_full_native_reward','matched_cadence') or name.startswith(('same_motor','own_return_')):
                            attrs=[probe_prefix(native/'trials'/a/(i+'.npz'),native/'trials'/b/(i+'.npz')) for i in cases]
                            v['common_action_prefix_controls']=sum(p['controls_before_first_clock_disagreement'] for p in attrs)
                            v['common_action_prefix_differences']=sum(p['prefix_command_differences'] for p in attrs)
                        paired[a+' vs '+b]=v
                groups[name+'/'+wave][group]=dict(totals=group_summ,paired=paired)
    out=dict(credit_lock=sha(credit/'primary/models/decision_lock.json'),source_init=sorted({r['init'] for r in source}),
             target_init=sorted({r['init'] for r in roster}),physical_overlap=0,
             methods={k:dict(available=len(v),total=totals(list(v.values()))) for k,v in ledgers.items()},matched=groups)
    write(credit/output,out);print({k:len(v) for k,v in ledgers.items()},list(groups),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('credit',type=Path);p.add_argument('native',type=Path);p.add_argument('models',type=Path);p.add_argument('--output',default='target_audit.json');a=p.parse_args();check(a.credit,a.native,a.models,a.output)
