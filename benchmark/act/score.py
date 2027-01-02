"""Audit concrete native starts, action/renewal probability and paired success learning curves."""
import argparse,csv,hashlib,json,math,os,time
from collections import defaultdict
from pathlib import Path
import numpy as np
DEFAULT=Path('/media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1/act')
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,x):
    t=p.with_suffix(f'.{os.getpid()}.part');t.write_text(json.dumps(x,indent=2));t.replace(p)
def grade(root,full=False):
    reg=read(root/'registry/registration.json');held=read(root/'registry/held.json')['cases'];roster={x['id']:x for x in held}
    stages=read(root/'profiles/budgets.json')['checkpoints'];cases=defaultdict(dict);fingerprints=defaultdict(set);eventrows=[]
    secondary_rows=[];wcache={};points=[];source_counts=defaultdict(lambda:[0,0,0,0]);sigs=defaultdict(set);missing=[]
    for path in root.glob('runs/*/*/*/*.json'):
        role,arm,step=path.parts[-4:-1];step=int(step)
        r=read(path);p=path.with_suffix('.npz')
        if not p.is_file():missing.append(str(p.relative_to(root)));continue
        if sha(p)!=r['raw_sha256']:raise RuntimeError(f'raw digest {p}')
        cid=r['case_id'];assert arm==r['arm'] and r['success']==int(all(r['goals'])) and r['seed']==11
        key=(role,step,arm,cid)
        with np.load(p,allow_pickle=False) as t:
            a=t['action'];la=t['launch'];n=len(a);assert len(t['realq'])==n and n==r['controls'] and len(la)==r['plans'] and np.isfinite(a).all()
            assert np.array_equal(np.flatnonzero(t['renew']),la) and np.array_equal(t['coefficient'],np.full(len(la),2*r['success']-1))
            if role=='geometry_fixed10':assert np.array_equal(la,np.arange(0,n,10))
            if arm=='geometry_return':
                for b in range(n//60):assert np.count_nonzero((la>=60*b)&(la<60*(b+1)))==6
            else:assert np.array_equal(la,np.arange(0,n,100 if role=='fixed100' else 10))
            if role=='source':
                mu,z=t['mean'],t['z'];lp=(-.5*((z-mu)/.35)**2-math.log(.35)-.5*math.log(2*math.pi)).sum(-1)
                assert np.max(np.abs(t['zlp']-lp))<.005
                owners=t['owner'][t['optional']];clp=t['clp'][t['optional']];chunk_lp=np.zeros(len(la))
                if len(owners):assert owners.min()>=0;np.add.at(chunk_lp,owners,clp)
                assert np.isclose(chunk_lp.sum(),clp.sum(),atol=2e-4)
                s=source_counts[(step,arm)];s[0]+=1;s[1]+=r['success'];s[2]+=len(la);s[3]+=int(t['optional'].sum())
        if role=='source':sigs[(step,cid)].add((r['initial_sha256'],r['sensors_sha256']));continue
        assert cid in roster and r['horizon']==roster[cid]['horizon']
        fingerprints[cid].add((r['initial_sha256'],r['sensors_sha256']))
        m=root/'models'/f'{arm}_{step}.json'
        if not m.exists():continue
        ck=read(m);assert ck['sha256']==r['checkpoint_sha256']
        e=dict(family='act',arm=arm,seed=11,step=step,case_id=cid,success=r['success'],initial_sha256=r['initial_sha256'],checkpoint_sha256=r['checkpoint_sha256'],raw_sha256=r['raw_sha256'],gpu_hours=ck.get('total_training_gpu_seconds',ck['train_gpu_seconds'])/3600,control_steps=n,plans=len(la))
        cases[role,step,arm][cid]=e
        if role=='held':eventrows.append(e)
        else:secondary_rows.append(e|{'operating_point':role})
    assert all(len(v)==1 for v in fingerprints.values()) and all(len(v)==1 for v in sigs.values()),'physical starting mismatch'
    eventrows.sort(key=lambda x:(x['step'],x['arm'],x['case_id']));columns=['family','arm','seed','step','case_id','success','initial_sha256','checkpoint_sha256','raw_sha256','gpu_hours','control_steps','plans']
    dst=root/'held.csv';tmp=dst.with_suffix('.part')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(eventrows)
    tmp.replace(dst)
    secondary=root/'held_secondary.csv'
    with secondary.with_suffix('.part').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['operating_point']+columns);w.writeheader();w.writerows(sorted(secondary_rows,key=lambda y:(y['operating_point'],y['case_id'])))
    secondary.with_suffix('.part').replace(secondary)
    comparisons=[]
    for stage in stages:
        for arm,baseline in [('native_return','native'),('geometry_return','native_return'),('geometry_return','native')]:
            aa,bb=cases['held',stage,arm],cases['held',stage,baseline]
            if len(aa)!=80 or len(bb)!=80:continue
            keys=sorted(aa);D=np.array([aa[k]['success']-bb[k]['success'] for k in keys]);tasks=sorted({(roster[k]['suite'],roster[k]['task']) for k in keys})
            d=np.array([np.mean([x for k,x in zip(keys,D) if (roster[k]['suite'],roster[k]['task'])==t]) for t in tasks])
            ci=100*np.quantile(np.random.default_rng(123).choice(d,(10000,40)).mean(1),[.025,.975])
            comparisons.append(dict(step=stage,arm=arm,reference=baseline,wins=int((D>0).sum()),losses=int((D<0).sum()),paired_pp=float(100*D.mean()),task_bootstrap95=ci.tolist()))
    interventions=[]
    last=stages[-1]
    for observed,reference,arm in [('held','geometry_fixed10','geometry_return'),('fixed100','held','native'),('sample_learned','sample_zero','native_return'),('sample_learned','held','native_return')]:
        aa,bb=cases[observed,last,arm],cases[reference,last,arm]
        if len(aa)!=80 or len(bb)!=80:continue
        tasks=defaultdict(list);wins=losses=0;prefix=[]
        for cid in sorted(aa):
            assert aa[cid]['checkpoint_sha256']==bb[cid]['checkpoint_sha256']
            delta=aa[cid]['success']-bb[cid]['success'];tasks[(roster[cid]['suite'],roster[cid]['task'])].append(delta)
            wins+=int(delta>0);losses+=int(delta<0)
            if reference=='geometry_fixed10':
                pp=[root/'runs'/z/arm/str(last)/(cid+'.npz') for z in (observed,reference)]
                with np.load(pp[0]) as a,np.load(pp[1]) as b:
                    n=min(len(a['action']),len(b['action']));changed=np.flatnonzero(a['renew'][:n]!=b['renew'][:n]);k=int(changed[0]) if len(changed) else n
                    prefix.append(dict(case=cid,length=k,first_timing_difference=int(changed[0]) if len(changed) else None,action_abs_max=float(np.abs(a['action'][:k]-b['action'][:k]).max(initial=0)),proprio_abs_max=float(np.abs(a['realq'][:k]-b['realq'][:k]).max(initial=0))))
        ds=np.array([np.mean(v) for v in tasks.values()]);ci=100*np.quantile(np.random.default_rng(772).choice(ds,(10000,40)).mean(1),[.025,.975])
        effect=dict(condition=observed,reference=reference,arm=arm,step=last,common_weight=True,solves=sum(y['success'] for y in aa.values()),reference_solves=sum(y['success'] for y in bb.values()),paired_n=80,wins=wins,losses=losses,paired_pp=100*float(ds.mean()),task_bootstrap95=ci.tolist())
        if prefix:
            effect.update(exact_physical_command_prefixes=sum(x['action_abs_max']==0 and x['proprio_abs_max']==0 for x in prefix),max_predivergence_action_error=max(x['action_abs_max'] for x in prefix))
            save(root/'profiles/same_motor_timing_prefixes.json',prefix)
        interventions.append(effect)
    for (role,step,arm),v in cases.items():
        if not v:continue
        task_sums=defaultdict(int)
        for cid,item in v.items():task_sums[(roster[cid]['suite'],roster[cid]['task'])]+=item['success']
        points.append(dict(tasks_with_a_solve=sum(k>0 for k in task_sums.values()),tasks_solving_both=sum(k==2 for k in task_sums.values()),role=role,step=step,arm=arm,success=sum(x['success'] for x in v.values()),n=len(v),calls=sum(x['plans'] for x in v.values()),controls=sum(x['control_steps'] for x in v.values()),by_suite={s:sum(x['success'] for cid,x in v.items() if roster[cid]['suite']==s) for s in ('spatial','object','goal','10')}))
    out=dict(primary_verified=len(eventrows),source_verified=sum(x[0] for x in source_counts.values()),rows=points,comparisons=comparisons,same_weight_interventions=interventions,pending_raw=len(missing),native_return_source={f'{s}_{a}':dict(zip(('episodes','solves','actual_chunks','optional_renewals'),v)) for (s,a),v in source_counts.items()})
    save(root/'results.json',out)
    if full:
        assert out['primary_verified']==720 and out['source_verified']==360 and sum(x['n'] for x in points if x['role']=='fixed100')==80
        assert len(secondary_rows)==320 and len([x for x in points if x['role']!='held' and x['n']==80])==4
        for s in stages:
            ww=[read(root/'models'/f'{a}_{s}.json') for a in ('native','native_return','geometry_return')]
            assert len({x['common_init'] for x in ww})==len({x['source_draw_sha'] for x in ww})==1
        assert len(list((root/'models').glob('*.json')))==18
        received_exposure=read(root/'profiles/data_exposure.json')
        assert all(read(p)['source_draw_sha']==received_exposure[str(read(p)['step'])]['source_draw_sha'] for p in (root/'models').glob('*.json'))
        from wide_score import deterministic_digest
        equality={}
        for s in stages:
            native=deterministic_digest(root/'models'/f'native_{s}.pt')
            rewarded=deterministic_digest(root/'models'/f'native_return_{s}.pt')
            equality[str(s)]=dict(native=native,native_return=rewarded,exact=native==rewarded)
        save(root/'profiles/conventional_motor_equality.json',equality)
        allfiles=[p for p in root.rglob('*') if p.is_file() and p.relative_to(root).parts[0] in ('models','runs','profiles','return','registry')]
        hashes={str(p.relative_to(root)):sha(p) for p in sorted(allfiles)}
        for pp in (root/'models').glob('*.json'):
            x=read(pp);pt=pp.with_suffix('.pt')
            assert hashes[str(pt.relative_to(root))]==x['sha256']
        save(root/'checksums.json',hashes)
        save(root/'verified.json',dict(held=720,source=360,secondary=320,cadence100=80,model_files=len(list((root/'models').glob('*.pt'))),checksums_sha=sha(root/'checksums.json'),held_csv_sha=sha(dst),results_sha=sha(root/'results.json'),wide_receipt_sha=sha(root/'wide/verified.json'),followup_receipt_sha=sha(root/'followup/verified.json'),intermediate_receipt_sha=sha(root/'intermediate_timing/verified.json'),warm_receipt_sha=sha(root/'warm/verified.json'),inference_cost_sha=sha(root/'profiles/inference_cost.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path,default=DEFAULT,nargs='?');p.add_argument('--final',action='store_true');a=p.parse_args();print(grade(a.root,a.final)['primary_verified'])
