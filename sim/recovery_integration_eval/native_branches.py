"""Check paired motor interventions from native control arrays and signed policy receipts."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import json
import numpy as np
from PIL import Image
from common import digest, paired, read, save

ARMS=('carry','early_refresh','late_refresh','early_retry','late_retry')
CATEGORIES=('no target contact','target contact','bilateral grasp','held lift')


def raw_digest_map(path):
    mapped={}
    for line in path.read_text().splitlines():
        try:
            v=json.loads(line)
        except json.JSONDecodeError:
            continue
        name=v.get('name',v.get('path'))
        if name is not None:
            mapped[name]=v.get('sha',v.get('sha256'))
    return mapped


def load(path, film):
    keys='id arm initial success steps trigger early late fork prefix_audit prefix_controls actor_sha256 frames physics front_hash wrist_hash q_hash z q a prev ticks launch proposal truth_objects truth_target truth_touch truth_grasp truth_rise truth_clauses'.split()
    if film:keys+=['rgb','wrist']
    with np.load(path) as z:
        return {k:z[k] for k in keys}


def sheet(path,frames):
    h,w=frames.shape[1:3];contact=Image.new('RGB',(8*w,((len(frames)+7)//8)*h))
    for i,f in enumerate(frames):contact.paste(Image.fromarray(f),(i%8*w,i//8*h))
    contact.save(path,quality=78,method=2)


def inspect(z, arm, case, film_root):
    n=int(z['steps']);fork=int(z['fork']);launch=z['launch'].astype(int);plans=z['proposal']
    a=z['a'];q=z['q'];prev=z['prev']
    assert str(z['id'])==case['id'] and str(z['arm'])==arm and n==len(a)==len(q)==len(prev)
    assert np.array_equal(prev[1:],a[:-1]) and np.array_equal(prev[0],np.zeros(7))
    assert np.array_equal(z['ticks'],np.arange(n)) and plans.shape==(len(launch),20,7)
    assert n+1==len(z['physics'])==len(z['truth_grasp'])==len(z['truth_rise'])==len(z['truth_clauses'])
    j=int(z['truth_target']);target=str(z['truth_objects'][j]);assert target==case['meta']['object']
    g=z['truth_grasp'][:,j];h=z['truth_rise'][:,j];touch=z['truth_touch'][:,j].any(axis=1)
    stage=np.where(g&(h>=.025),3,np.where(g,2,touch.astype(int))).astype(np.int8)
    # The competence endpoint is the actual simulator predicate. Preserve its separate value.
    if bool(z['success']):assert z['truth_clauses'][-1].all()
    scripted=arm.endswith('retry') and fork>=0
    coverage=n if not scripted else fork
    expected=list(range(0,coverage,10))
    if arm.endswith('refresh') and fork>=0:expected.append(fork)
    assert np.array_equal(launch,sorted(expected)),(case['id'],arm,launch,sorted(expected))
    ticks=np.arange(coverage)
    ix=np.searchsorted(launch,ticks,side='right')-1
    assert np.array_equal(a[:coverage],plans[ix,ticks-launch[ix]])
    if scripted:
        assert np.all(a[fork:min(fork+32,n),6]==-1)
    result=dict(success=bool(z['success']),steps=n,calls=len(launch),candidate_realized=int(fork>=0),
                actor_controls=coverage,reference_controls=n-coverage,target=target,best_stage=int(stage.max()),
                held_ticks=int(np.sum(stage==3)),last_stage=int(stage[-1]),first_lift=int(np.argmax(stage==3)) if np.any(stage==3) else None,
                source_trigger=str(z['trigger']),closed_clauses=z['truth_clauses'][-1].astype(int).tolist(),fork=fork)
    if film_root:
        media=dict(ticks=z['frames'].tolist(),w=z['rgb'].shape[2],h=z['rgb'].shape[1],
                   stage=stage.tolist(),height_mm=np.round(h.astype(float)*1000,1).tolist(),applied_grip=np.sign(a[:,6]).astype(int).tolist())
        for k in ('rgb','wrist'):
            filename=case['id']+'_'+arm+'_'+k+'.webp'
            sheet(film_root/filename,z[k])
            media[k]='prospective/'+filename
        result['film']=media
    return result,stage


def verify_prefix(carry,z,arm):
    fork=int(z['fork'])
    n=len(carry['a']) if fork<0 else fork
    assert n==int(z['prefix_controls'])
    assert str(carry['initial'])==str(z['initial'])
    for key in ('physics','q_hash','truth_rise','truth_touch','truth_grasp','truth_clauses'):
        assert np.array_equal(carry[key][:n+1],z[key][:n+1]),(str(z['id']),arm,key,n)
    assert np.array_equal(carry['a'][:n],z['a'][:n])
    if fork<0:assert len(carry['a'])==len(z['a'])
    audit=json.loads(str(z['prefix_audit']))
    for key in ('physics','q_hash','front_hash','wrist_hash'):
        assert audit[key]==int(np.sum(carry[key][:n+1]!=z[key][:n+1]))
    assert audit['applied']==audit['initial']==0
    m=min(n+1,len(z['z']),len(carry['z']))
    token_disagreements=int(np.any(carry['z'][:m]!=z['z'][:m],axis=1).sum())
    return dict(prefix_controls=n,**audit,visual_token=token_disagreements)


def disagreement(carry,z,t):
    if t<0:return None
    assert t%10==5
    old=carry['proposal'][np.flatnonzero(carry['launch']==t-5).item(),5:10]
    new=z['proposal'][np.flatnonzero(z['launch']==t).item(),:5]
    diff=np.abs(new.astype(float)-old.astype(float))
    actual=min(len(carry['a'])-t,len(z['a'])-t,5)
    a=carry['a'][t:t+actual];b=z['a'][t:t+actual]
    assert np.array_equal(a,old[:actual]) and np.array_equal(b,new[:actual])
    changed=np.flatnonzero(np.any(a!=b,axis=1))
    return dict(retained_five=old.round(5).tolist(),fresh_five=new.round(5).tolist(),
                any_different=bool(diff.any()),arm_mae=float(diff[:,:6].mean()),
                translation_mae=float(diff[:,:3].mean()),rotation_mae=float(diff[:,3:6].mean()),
                changed_gripper_signs=int(np.sum((new[:,6]>0)!=(old[:,6]>0))),
                applied_before_first_change=int(changed[0]) if len(changed) else actual,
                comparable_controls=int(actual),mean_abs_by_planned_tick=diff.mean(axis=1).tolist())


def gate_scores(rows,decisions):
    byid={d['id']:d for d in decisions}
    assert len(byid)==len(rows)==len(decisions)
    result={}
    for family in ('act_query','reference_retry'):
        names=set(byid[rows[0]['id']][family])
        models={}
        for model in sorted(names):
            actions=[];qs=[];solved=[];cost=[];reference_steps=[];elective=[]
            for r in rows:
                pred=byid[r['id']][family][model];choice=pred['choice']
                assert choice in ('carry',*(ARMS[1:3] if family=='act_query' else ARMS[3:]))
                output=r['arms'][choice]
                av=byid[r['id']]['available']
                assert av['early']==(r['early']>=0) and av['late']==(r['late']>=0)
                if 'per_seed' in pred:
                    e=av['early'] and pred['early_utility']>0
                    l=(not e) and av['late'] and pred['late_utility']>0
                    early,late=ARMS[1:3] if family=='act_query' else ARMS[3:]
                    assert choice==(early if e else late if l else 'carry')
                    for stage in ('early','late'):
                        assert abs(np.mean(pred['per_seed'][stage])-pred[stage+'_utility'])<3e-6
                actions.append(choice);qs.append(output['calls']);solved.append(output['success'])
                cost.append(output['steps']);reference_steps.append(output['reference_controls']);elective.append(output['candidate_realized'])
            choices_by_task={r['task'] for r in rows}
            blind=0.
            for task in choices_by_task:
                indices=[i for i,r in enumerate(rows) if r['task']==task];freq=Counter(actions[i] for i in indices)
                blind+=sum(freq[a]/len(indices)*sum(rows[i]['arms'][a]['success'] for i in indices) for a in freq)
            models[model]=dict(vs_carry=paired(solved,[r['arms']['carry']['success'] for r in rows],[r['task'] for r in rows]),
                               choices=dict(Counter(actions)),actual_queries=sum(qs),controls=sum(cost),reference_controls=sum(reference_steps),
                               realized_elective=sum(elective),blind_expected=blind)
        result[family]=models
    return result


def learned_contrasts(rows,decisions):
    index={r['id']:r for r in decisions}
    report={}
    for family,arms in [('act_query',ARMS[1:3]),('reference_retry',ARMS[3:])]:
        report[family]={}
        for cohort,cases in [('all',rows),('represented',[r for r in rows if not r['heldout']]),('withheld',[r for r in rows if r['heldout']])]:
            groups={}
            for seed_ix in (None,0,1,2):
                if not cases:continue
                choices={}
                for name in ['signed','direct','blind_signed','age']:
                    out=[]
                    for r in cases:
                        d=index[r['id']];pred=d[family][name]
                        if seed_ix is None:a=pred['choice']
                        else:
                            early=d['available']['early'] and pred['per_seed']['early'][seed_ix]>0
                            late=d['available']['late'] and pred['per_seed']['late'][seed_ix]>0
                            a=arms[0] if early else arms[1] if late else 'carry'
                        out.append(a)
                    choices[name]=out
                choices.update(always_early=[arms[0]]*len(cases),always_late=[arms[1]]*len(cases),carry=['carry']*len(cases))
                worlds={k:[r['arms'][a]['success'] for r,a in zip(cases,v)] for k,v in choices.items()}
                tasks=[r['task'] for r in cases]
                groups['ensemble' if seed_ix is None else str((11,22,33)[seed_ix])]={
                    'goals':{k:sum(v) for k,v in worlds.items()},
                    'signed_vs':{k:paired(worlds['signed'],v,tasks) for k,v in worlds.items() if k!='signed'},
                    'action_disagreements_signed_direct':sum(a!=b for a,b in zip(choices['signed'],choices['direct']))}
            report[family][cohort]=groups
    return report


def run(root,split,model_dir,approved,media):
    native=root/'native';base=native/split
    reg=read(native/'protocol.json')
    cases=[r for r in reg['rows'] if r['split']==split]
    assert len(cases)=={'source':60,'test':90}[split]
    if split=='test':
        lock=model_dir/'decision_lock.json';assert approved and digest(lock)==approved
        info=read(lock);decision_path=model_dir/'test_decisions.json'
        assert digest(decision_path) in json.dumps(info)
        decisions=read(decision_path)['rows']
        assert len(decisions)==len(cases) and {r['id'] for r in decisions}=={r['id'] for r in cases}
    folder=base/('sealed' if split=='test' else 'branches')
    media_dir=root/'reader/prospective' if media else None
    if media_dir:media_dir.mkdir(exist_ok=True)
    received=raw_digest_map(native/'transfer.jsonl')
    rows=[];hashes={};prefix_counts=0
    for c in cases:
        paths=[folder/f'{c["id"]}_{arm}.npz' for arm in ARMS]
        matrices={}
        for arm,p in zip(ARMS,paths):
            key=str(p.relative_to(native));d=digest(p);hashes[key]=d
            assert received.get(key)==d,('Missing or incorrect producer digest',key)
            matrices[arm]=load(p,media)
        carry=matrices['carry']
        early=int(matrices['early_refresh']['fork']);late=int(matrices['late_refresh']['fork'])
        assert early==int(matrices['early_retry']['fork']) and late==int(matrices['late_retry']['fork'])
        for phase,actual in [('early',early),('late',late)]:
            scheduled=int(carry[phase]);assert actual==(scheduled if 0<=scheduled<len(carry['a']) else -1)
        row=dict(id=c['id'],task=c['task_name'],instruction=c['meta']['instruction'],init=c['init'],mode=c['mode'],
                 heldout=c['meta']['heldout'],early=early,late=late,scheduled_late=int(carry['late']),start=str(carry['initial']),trigger=str(carry['trigger']),arms={},plan={})
        for arm,z in matrices.items():
            assert str(z['actor_sha256'])==reg['actor_sha256']
            r,stages=inspect(z,arm,c,media_dir);row['arms'][arm]=r
            if arm=='carry':
                row['decision_stage']={k:int(stages[t]) if t>=0 else None for k,t in [('early',early),('late',late)]}
            else:
                r['prefix_match']=verify_prefix(carry,z,arm)
                prefix_counts+=r['prefix_match']['prefix_controls']
                if arm.endswith('refresh'):row['plan'][arm]=disagreement(carry,z,r['fork'])
        rows.append(row)
    cohorts={'all':rows,'represented':[r for r in rows if not r['heldout']],'withheld':[r for r in rows if r['heldout']]}
    for k in ('mode','task'):
        cohorts.update({str(val):[r for r in rows if r[k]==val] for val in sorted({r[k] for r in rows})})
    comparisons={}
    for name,subset in cohorts.items():
        if not subset:continue
        comparisons[name]={}
        for arm1,arm2 in [(arm,'carry') for arm in ARMS]+[('early_retry','early_refresh'),('late_retry','late_refresh')]:
            v=paired([r['arms'][arm1]['success'] for r in subset],[r['arms'][arm2]['success'] for r in subset],[r['task'] for r in subset])
            v.update(actual_act_calls=sum(r['arms'][arm1]['calls'] for r in subset),applied_controls=sum(r['arms'][arm1]['steps'] for r in subset),
                     reference_controls=sum(r['arms'][arm1]['reference_controls'] for r in subset),realized_elective=sum(r['arms'][arm1]['candidate_realized'] for r in subset),
                     held_lift=sum(r['arms'][arm1]['best_stage']==3 for r in subset))
            comparisons[name][arm1+' vs '+arm2]=v
    exactness={}
    for arm in ARMS[1:]:
        detailed={}
        for label,keys in [('physics and commands',('physics','q_hash','applied','initial')),
                           ('consumed policy features',('physics','q_hash','applied','visual_token')),
                           ('exterior and wrist',('physics','q_hash','applied','front_hash','wrist_hash'))]:
            pool=[r for r in rows if not any(r['arms'][arm]['prefix_match'][k] for k in keys)]
            detailed[label]=paired([r['arms'][arm]['success'] for r in pool],[r['arms']['carry']['success'] for r in pool],[r['task'] for r in pool])
        counts={key:sum(r['arms'][arm]['prefix_match'][key] for r in rows) for key in ('front_hash','wrist_hash','visual_token')}
        exactness[arm]=dict(sensitivity=detailed,mismatched_ticks=counts)
    metrics={}
    for arm in ARMS[1:3]:
        vals=[r for r in rows if r['plan'][arm] is not None]
        by_key={k:[r['plan'][arm][k] for r in vals] for k in ('arm_mae','translation_mae','rotation_mae','changed_gripper_signs','any_different','applied_before_first_change')}
        metrics[arm]=dict(eligible=len(vals),any_change=sum(by_key['any_different']),any_gripper_change=int(np.sum(np.array(by_key['changed_gripper_signs'])>0)),
                          distributions={k:dict(min=float(min(v)),median=float(np.median(v)),max=float(max(v))) for k,v in by_key.items() if v})
    summary=dict(split=split,cases=len(rows),branches=len(hashes),verified_prefix_controls=prefix_counts,
                 physics_sha256=digest(native/'protocol.json'),matched_cases=len(rows),prefix_fairness=exactness,groups=comparisons,plan_changes=metrics)
    if split=='test':
        summary['gate_lock_sha256']=approved;summary['gate_scores']=gate_scores(rows,decisions)
        summary['gate_contrasts']=learned_contrasts(rows,decisions)
        from source_rules import score
        summary['source_constant_controls']=score(read(root/'analysis/source_rules.json'),rows)
        for r in rows:
            pred=next(d for d in decisions if d['id']==r['id'])
            r['gates']={f:{k:v['choice'] for k,v in pred[f].items()} for f in ('act_query','reference_retry')}
    save(root/'analysis'/f'native_{split}_hashes.json',hashes)
    save(root/'analysis'/f'native_{split}_cases.json',rows)
    save(root/'analysis'/f'native_{split}.json',summary)
    print(json.dumps({k:v['a'] for k,v in comparisons['all'].items()}))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('split',choices=['source','test']);p.add_argument('--lock-sha');p.add_argument('--model-dir',type=Path);p.add_argument('--film',action='store_true')
    a=p.parse_args();run(a.root,a.split,a.model_dir,a.lock_sha,a.film)
