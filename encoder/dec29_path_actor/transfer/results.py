"""Full matched native success, causal disturbance and order-preservation analysis."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def load(p):return json.loads(p.read_text())
def dump(p,v):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(v,indent=2,allow_nan=False));tmp.replace(p)
def stress_params(case):
    h=hashlib.sha256(f"transfer-path-v1/{case['suite']}/{case['task']}/{case['init']}".encode()).digest()
    return (34,54)[h[0]%2],h[1]%2,(-.8,.8)[h[2]%2]
def suite_ci(values):
    # Each observation is an instruction-level difference or mean; resample within the native suite.
    groups={}
    for suite,task,value in values:groups.setdefault(suite,[]).append(value)
    rng=np.random.default_rng(81137);samples=0
    for vs in groups.values():
        vs=np.array(vs);idx=rng.integers(0,len(vs),(12000,len(vs)));samples=samples+vs[idx].sum(1)
    return (np.percentile(samples/len(values),[2.5,97.5])*100).tolist()
def verify(root,wave='full'):
    spec=load(root/'protocol.json');lock=load(root/'lock.json');seal=sha(root/'lock.json');base=root.parent
    for rel,digest in lock['runtime'].items():assert sha(base/rel)==digest,(rel,'source integrity')
    for name,digest in lock['models'].items():
        regime,method,seed=name.split('_');folder=base if regime=='full' else root/'regimes'/regime
        p=folder/'models'/f'{method}_{seed}.pt';assert sha(p)==digest==load(p.with_suffix('.json'))['sha256']
    motor_stats={}
    for seed in spec['seeds']:
        state=torch.load(root.parent/'inputs'/f'predictive_{seed}.pt',weights_only=True,map_location='cpu')
        motor_stats[seed]=(state['am'].numpy(),state['astd'].numpy())
    order_strength={k:[] for k in spec['interventions']}
    rows={};registry={};paired_forks=[];perturb_forks=[];max_turn=0.;blocks=0;order_audit={k:dict(plans=0,genuine_interior_changes=0,max_endpoint_error=0.,max_multiset_error=0.) for k in spec['interventions']}
    models=[f'{regime}_{method}' for regime in ('quarter','half','full') for method in spec['methods']]+['parent_prior']
    cohort=spec['cohort'] if wave!='familiar_first' else [x for x in spec['cohort'] if x['family'] in ('seen','omitted')]
    inits=spec['inits'] if wave=='full' else spec['inits'][:1]
    output=root if wave=='full' else root/'interim'/wave
    output.mkdir(parents=True,exist_ok=True)
    for control in cohort:
      for init in inits:
        case={**control,'init':init};prefix=f"{case['suite']}_{case['task']}_{init}";digests=set();ports=set();params=stress_params(case)
        modes=models+(['full_'+m for m in spec['interventions']] if control['order'] else [])
        for seed in spec['seeds']:
          traces={}
          for stress in spec['stress']:
            for label in modes:
                regime,mode=label.split('_',1);tag=f'{prefix}_{seed}_{stress}_{label}';p=root/'test'/(tag+'.npz');receipt=load(root/'receipts'/(tag+'.json'))
                assert receipt['bytes']==p.stat().st_size and receipt['sha256']==sha(p)
                with np.load(p,allow_pickle=False) as d:
                    assert str(d['lock'])==seal and str(d['family'])==control['family'] and str(d['instruction'])==control['instruction']
                    assert d['init']==init and d['task']==control['task'] and d['suite']==control['suite'] and d['mode']==mode and d['stress']==stress and d['seed']==seed and d['regime']==regime
                    digests.add((str(d['camera']),str(d['start'])));ports.add(int(d['port']))
                    n=int(d['steps']);ok=int(d['success']);calls=d['calls'];assert ok or n==int(d['horizon'])
                    q=d['q'];u=d['action'];app=d['applied'];feedback=d['feedback'];assert q.shape==(n,8) and u.shape==app.shape==feedback.shape==(n,7)
                    assert np.isfinite(q).all() and np.isfinite(u).all() and np.all(feedback[calls]==0)
                    assert params==(int(d['onset']),int(d['axis']),float(d['override']))
                    onset,axis,mag=params;expected=u.copy()
                    if stress=='pulse':expected[onset:onset+6,axis]=mag
                    assert np.array_equal(app,expected)
                    expected=[];s=d['score'];threshold=float(d['threshold'])
                    for st in range(0,n,20):
                        expected.append(st);end=min(st+20,n);possible=np.arange(st+6,min(st+15,end))
                        if mode in ('fixed','prior'):cut=st+10
                        else:
                            sel=possible[(s[possible]>=threshold)|(possible==st+14)];cut=int(sel[0]) if len(sel) else n
                        if cut<end:expected.append(cut)
                    assert np.array_equal(calls,expected);blocks+=n//20;assert sum(calls<(n//20)*20)==2*(n//20)
                    m=d['mixed'];assert m.shape==(n,192) and np.isfinite(m).all()
                    if mode!='prior' and n>2:
                        v=np.diff(m.astype('float64'),axis=0);norm=np.maximum(np.linalg.norm(v,axis=1),1e-6);theta=.5*(1-(v[1:]*v[:-1]).sum(1)/(norm[:-1]*norm[1:]))
                        err=np.max(abs(theta-d['turn'][2:]));max_turn=max(max_turn,float(err));assert err<1e-4
                    plan=d['plan'];raw=d['fresh_plan'];ix=d['permutation'];assert plan.shape==raw.shape==(len(calls),20,7)
                    assert np.array_equal(plan,raw[np.arange(len(calls))[:,None],ix])
                    for j,call in enumerate(calls):
                        span=20-call%20;ids=np.arange(20)
                        if call%20 and mode in spec['interventions']:
                            interior=ids[1:span-1].copy()
                            ids[1:span-1]=interior[::-1] if mode=='order_reverse' else np.roll(interior,len(interior)//2)
                            am,asd=motor_stats[seed];a=raw[j,:span]*asd+am;b=plan[j,:span]*asd+am
                            delta=abs(np.clip(a[:,:6],-1,1)-np.clip(b[:,:6],-1,1))
                            order_strength[mode].append((float(delta.mean()),float(delta.max()),int(np.any((a[:,6]>0)!=(b[:,6]>0)))))
                            data=order_audit[mode];data['plans']+=1;data['genuine_interior_changes']+=int(np.any(raw[j,:span]!=plan[j,:span]))
                            endpoint=float(abs(raw[j,[0,span-1]]-plan[j,[0,span-1]]).max())
                            multiset=float(abs(np.sort(raw[j,:span],axis=0)-np.sort(plan[j,:span],axis=0)).max())
                            data['max_endpoint_error']=max(endpoint,data['max_endpoint_error']);data['max_multiset_error']=max(multiset,data['max_multiset_error'])
                        assert np.array_equal(ids,ix[j])
                    assert d['frames'][0]==0 and d['frames'][-1]==n and len(d['frames'])==len(d['rgb'])
                    flags=d['goal_history'];assert len(flags)==n+1 and flags.shape[1]==len(json.loads(str(d['goal_clauses'])))
                    assert bool(flags[-1].all())==bool(ok)
                    eligible=~flags[0];anynew=flags[:,eligible].any(0);finalnew=flags[-1,eligible]
                    phases=(calls[calls%20!=0]%20).tolist()
                    row=dict(suite=case['suite'],task=case['task'],init=init,family=case['family'],seed=seed,stress=stress,controller=label,success=ok,steps=n,calls=len(calls),
                        phases=phases,components=len(eligible),initially_false=int(eligible.sum()),new_by_end=int(finalnew.sum()),ever_new=int(anynew.sum()),feedback_ticks=int((abs(feedback).max(1)>1e-7).sum()),file=p.name,port=int(d['port']))
                    rows[(case['suite'],case['task'],init,seed,stress,label)]=row
                    traces[stress,label]=dict(c=calls,q=q,u=u,m=m,tok=d['token'],raw=raw,app=app)
          for label in modes:
            u=traces['clean',label];v=traces['pulse',label];n=min(len(u['q']),len(v['q']));onset=params[0];t=min(n,onset)
            strict=np.array_equal(u['u'][:t],v['u'][:t]) and np.array_equal(u['q'][:min(t+1,n)],v['q'][:min(t+1,n)])
            sc=np.setxor1d(u['c'][u['c']<n],v['c'][v['c']<n]);actual=np.flatnonzero(np.max(abs(u['app'][:n]-v['app'][:n]),1)>1e-6)
            upcoming=20*(onset//20+1)
            after=lambda record:record['c'][(record['c']>=upcoming+6)&(record['c']<=upcoming+14)&(record['c']<n)]
            xc,yc=after(u),after(v)
            perturb_forks.append(dict(case=prefix,seed=seed,controller=label,strict_prefix=bool(strict),pulse_reached=onset<n,first_applied_difference=int(actual[0]) if len(actual) else None,
                first_changed_clock=int(sc[0]) if len(sc) else None,
                next_controllable_shift=(int(yc[0])-int(xc[0])) if len(xc) and len(yc) else None,
                first_common_opportunity_shift=(int(v['c'][(v['c']>onset)&(v['c']<n)][0])-int(u['c'][(u['c']>onset)&(u['c']<n)][0])) if any((u['c']>onset)&(u['c']<n)) and any((v['c']>onset)&(v['c']<n)) else None,
                physical_gap_mm_at_four_controls=float(1000*np.linalg.norm(u['q'][onset+4,:3]-v['q'][onset+4,:3])) if onset+4<n else None))
          if control['order']:
            for stress in spec['stress']:
                normal=traces[stress,'full_geometry']
                for typ in spec['interventions']:
                    alt=traces[stress,'full_'+typ];n=min(len(alt['q']),len(normal['q']))
                    ix=next((i for i,c in enumerate(normal['c']) if c%20),None)
                    if ix is None:continue
                    t=int(normal['c'][ix]);end=min(n,t+1)
                    paired_forks.append(dict(case=prefix,seed=seed,stress=stress,method=typ,
                        identical_through_issue=bool(np.array_equal(normal['q'][:end],alt['q'][:end]) and np.array_equal(normal['u'][:end],alt['u'][:end]) and np.array_equal(normal['m'][:end],alt['m'][:end])),
                        first_segment_peak_arm_change=float(abs(normal['u'][t:min(n,(t//20+1)*20),:6]-alt['u'][t:min(n,(t//20+1)*20),:6]).max(initial=0.)),
                        next_block_gap_mm=float(1000*np.linalg.norm(normal['q'][(t//20+1)*20,:3]-alt['q'][(t//20+1)*20,:3])) if (t//20+1)*20<n else None,
                        same_fresh_token=bool(np.array_equal(normal['tok'][ix],alt['tok'][ix])),same_fresh_plan=bool(np.array_equal(normal['raw'][ix],alt['raw'][ix])),
                        motor_actually_changed=bool(np.any(normal['u'][:n]!=alt['u'][:n]))))
        assert len(digests)==len(ports)==1,(prefix,digests,ports)
        registry[prefix]=dict(initial=next(iter(digests))[1],port=next(iter(ports)),runs=len(modes)*len(spec['seeds'])*len(spec['stress']))
    expected=len(inits)*len(spec['stress'])*len(spec['seeds'])*sum(len(models)+(len(spec['interventions']) if c['order'] else 0) for c in cohort)
    assert len(rows)==expected
    if wave=='full':assert len(rows)==len(list((root/'test').glob('*.npz')))==spec['native']
    def tall(subset,stress,label,seed=None):
        rr=[r for r in rows.values() if r['family'] in subset and r['stress']==stress and r['controller']==label and (seed is None or r['seed']==seed)]
        phases=[v for r in rr for v in r['phases']]
        return dict(goals=sum(r['success'] for r in rr),n=len(rr),plans=sum(r['calls'] for r in rr),steps=sum(r['steps'] for r in rr),
                    feedback_ticks=sum(r['feedback_ticks'] for r in rr),new_clause_ever=sum(r['ever_new']>0 for r in rr),new_clause_at_end=sum(r['new_by_end']>0 for r in rr),phase_hist=np.bincount(np.array(phases,dtype=int)-6,minlength=9).tolist())
    def paired(subset,a,b,stress,otherstress=None):
        diffs={};g=l=0
        for (s,t,i,k,st,m),r in rows.items():
            if r['family'] not in subset or st!=stress or m!=a:continue
            other=rows.get((s,t,i,k,otherstress or stress,b))
            if other is None:continue
            d=r['success']-other['success'];g+=d>0;l+=d<0;diffs.setdefault((s,t),[]).append(d)
        by=[(s,t,float(np.mean(ds))) for (s,t),ds in diffs.items()]
        if not by:return None
        n=sum(len(v) for v in diffs.values())
        return dict(first=a,second=b,first_stress=stress,second_stress=otherstress or stress,n=n,gained=int(g),lost=int(l),
                    delta_pp=100*(g-l)/n,instruction_interval=suite_ci(by),instruction_net={f'{s}_{t}':int(sum(ds)) for (s,t),ds in diffs.items()})
    labels=models+['full_'+m for m in spec['interventions']]
    families={'familiar':['seen','omitted'],'seen':['seen'],'omitted':['omitted'],'withheld':['withheld10','unseen90'],'withheld10':['withheld10'],'unseen90':['unseen90']}
    summaries={}
    for group,allowed in families.items():
        what={}
        for stress in spec['stress']:
            contrasts={}
            for regime in ('quarter','half','full'):
                for alt in ('direct','fixed'):contrasts[f'{regime}_geometry_vs_{alt}']=paired(allowed,regime+'_geometry',regime+'_'+alt,stress)
                for m in spec['methods']:
                    if regime!='full':contrasts[f'{regime}_{m}_vs_full']=paired(allowed,f'{regime}_{m}',f'full_{m}',stress)
            for alt in spec['interventions']:contrasts[alt+'_vs_fresh_order']=paired(allowed,'full_'+alt,'full_geometry',stress)
            what[stress]=dict(total={m:tall(allowed,stress,m) for m in labels},seed={str(k):{m:tall(allowed,stress,m,k) for m in labels} for k in spec['seeds']},paired=contrasts)
        what['pulse_vs_clean']={m:paired(allowed,m,m,'pulse','clean') for m in labels}
        summaries[group]=what
    for mode,v in order_strength.items():
        z=np.array(v);o=order_audit[mode]
        o.update(mean_abs_arm_command_change=float(z[:,0].mean()),median_peak_arm_command_change=float(np.median(z[:,1])),
                 p90_peak_arm_command_change=float(np.percentile(z[:,1],90)),fraction_peak_below_002=float((z[:,1]<.02).mean()),
                 segments_with_planned_gripper_change=int(z[:,2].sum()))
        pairs=[x for x in paired_forks if x['method']==mode]
        gaps=[x['next_block_gap_mm'] for x in pairs if x['next_block_gap_mm'] is not None]
        o.update(first_segment_median_observed_gap_mm=float(np.median(gaps)) if gaps else None,
                 first_segment_median_peak_applied_arm_change=float(np.median([x['first_segment_peak_arm_change'] for x in pairs])))
    responses={}
    for m in models:
        rr=[v for v in perturb_forks if v['controller']==m and v['strict_prefix'] and v['first_common_opportunity_shift'] is not None]
        shift=np.array([v['first_common_opportunity_shift'] for v in rr])
        gaps=[v['physical_gap_mm_at_four_controls'] for v in rr if v['physical_gap_mm_at_four_controls'] is not None]
        available=np.array([v['next_controllable_shift'] for v in rr if v['next_controllable_shift'] is not None])
        responses[m]=dict(controllable_eligible=len(available),controllable_earlier=int((available<0).sum()),controllable_later=int((available>0).sum()),
                          controllable_equal=int((available==0).sum()),controllable_mean_shift=float(available.mean()) if len(available) else None,
                          any_later_clock_difference=sum(v['first_changed_clock'] is not None for v in rr),eligible=len(rr),earlier=int((shift<0).sum()),later=int((shift>0).sum()),equal=int((shift==0).sum()),
                          mean_shift=float(shift.mean()) if len(rr) else None,mean_four_control_pose_gap_mm=float(np.mean(gaps)) if gaps else None)
    dump(output/'trial_table.json',list(rows.values()));dump(output/'pairing.json',dict(starts=registry,distinct=len(registry),perturbation=perturb_forks,order=paired_forks))
    dump(output/'summary.json',dict(wave=wave,n=len(rows),source=spec['source_counts'],full_blocks=blocks,angle_max_abs=max_turn,order=order_audit,groups=summaries,pulse_timing=responses,
        exact_pulse_prefixes=sum(x['strict_prefix'] for x in perturb_forks),total_pulse_pairs=len(perturb_forks),
        exact_order_prefixes=sum(x['identical_through_issue'] and x['same_fresh_token'] and x['same_fresh_plan'] for x in paired_forks),total_order_pairs=len(paired_forks)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--wave',choices=('full','first_init','familiar_first'),default='full');args=p.parse_args();verify(args.root,args.wave)
