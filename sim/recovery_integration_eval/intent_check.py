"""Audit the physically applied, repeated, learned option against the original ACT branches."""
from pathlib import Path
import argparse
import json
import numpy as np
from common import read, save, digest, paired


def trajectory(path):
    with np.load(path) as f:
        # Exclude large RGB/features from this independent action and reset verifier.
        keys = ('id','initial','steps','success','fork','early','late','a','prev','launch',
                'proposal','physics','q_hash','front_hash','wrist_hash','truth_target','truth_rise',
                'truth_grasp','option_active','actor_sha256','gate_sha256','opportunities')
        return {k:f[k] for k in keys if k in f}


def audit_record(v,carry,policy,act_sha,gate_sha):
    n=int(v['steps']); fork=int(v['fork']); acts=v['a']; ticks=v['launch'].astype(int)
    assert str(v['initial'])==str(carry['initial']) and str(v['id'])==str(carry['id'])
    assert str(v['actor_sha256'])==act_sha
    clock=policy in ('signed','direct')
    if clock: assert str(v['gate_sha256'])==gate_sha
    assert np.array_equal(v['prev'][1:],acts[:-1])
    idx=np.searchsorted(ticks,np.arange(n),side='right')-1
    assert acts.shape==(n,7) and np.array_equal(acts,v['proposal'][idx,np.arange(n)-ticks[idx]])
    desired=sorted([*range(0,n,10)]+([fork] if fork>=0 else []))
    assert desired==ticks.tolist()
    expected=np.zeros(n,dtype=bool)
    if fork>=0 and not policy.endswith('neutral'):expected[fork:]=True
    assert np.array_equal(v['option_active'],expected)
    span=fork if fork>=0 else min(n,int(carry['steps']))
    hashes={k:int((v[k][:span+1]!=carry[k][:span+1]).sum()) for k in ('physics','q_hash','front_hash','wrist_hash')}
    assert hashes['physics']==hashes['q_hash']==0
    assert np.array_equal(v['a'][:span],carry['a'][:span])
    spikes=json.loads(str(v['opportunities']))
    assert [s['tick'] for s in spikes if s['trigger']]==([] if fork<0 else [fork])
    for step in spikes:
        if clock:
            assert abs(np.mean(step['per_seed'])-step['utility'])<=1e-5
            assert (step['utility']>0)==step['trigger']
    j=int(v['truth_target']);held=bool(np.any(v['truth_grasp'][:,j] & (v['truth_rise'][:,j]>=.025)))
    return dict(solved=bool(v['success']),lifted=held,calls=len(ticks),steps=n,option_ticks=int(expected.sum()),
                option_queries=int((ticks>=fork).sum()) if expected.any() else 0,fork=fork,
                identical_actions=span,different_prefix_sensor_ticks=hashes)


def run(root,main_sha,option_sha):
    native=root/'native';intent=native/'intent';fix=read(root/'analysis/native_test_cases.json')
    assert digest(root/'model/gates/decision_lock.json')==main_sha and digest(intent/'gates/weights_lock.json')==option_sha
    weights=digest(intent/'models/option11.pt');assert weights==read(intent/'models/weights_lock.json')['checkpoint']
    router=digest(intent/'gates/gates.pt')
    spec=read(intent/'protocol.json'); tasks_teaching={r['id'].split('_i')[0] for r in read(intent/'models/option11.json')['dataset']}
    lookup={r['id']:r for r in fix};assert set(lookup)==set(spec['target']) and len(lookup)==90
    arms=['early_active','late_active','signed','direct']
    for arm in arms:assert len(list((intent/'test'/arm).glob('*.npz')))==90,arm
    readings={};neutral={};hashes={}
    for key,r in lookup.items():
        base=trajectory(native/'test/sealed'/(key+'_carry.npz'))
        record={}
        for p in arms+['early_neutral','late_neutral']:
            path=intent/'test'/p/(key+'.npz')
            if not path.exists() and p.endswith('neutral'): continue
            v=trajectory(path);record[p]=audit_record(v,base,p,weights,router)
            hashes[str(path.relative_to(intent))]=digest(path)
            if p.endswith('neutral'):
                stage=p.split('_')[0]
                ref=trajectory(native/'test/sealed'/(key+'_'+stage+'_refresh.npz'))
                neutral.setdefault(p,[]).append(dict(id=key,commands_exact=np.array_equal(v['a'],ref['a']),
                    succeeded=bool(v['success']),refresh_succeeded=bool(ref['success']),steps=int(v['steps']),refresh_steps=int(ref['steps'])))
        for name in ('carry','early_refresh','late_refresh','early_retry','late_retry'):
            x=r['arms'][name];record[name]=dict(solved=bool(x['success']),lifted=x['best_stage']==3,calls=x['calls'],steps=x['steps'])
        readings[key]=record
    groups={'all':list(lookup),'correction_taught':[k for k,r in lookup.items() if r['task'] in tasks_teaching],
            'enrolled_without_successful_teaching':[k for k,r in lookup.items() if not r['heldout'] and r['task'] not in tasks_teaching],
            'recovery_unseen':[k for k,r in lookup.items() if r['heldout']]}
    effects={}
    for group,keys in groups.items():
        tasks=[lookup[k]['task'] for k in keys];effects[group]={}
        for a,b in [('signed','direct'),('signed','carry'),('direct','carry'),('early_active','early_refresh'),('late_active','late_refresh'),
                    ('early_active','early_retry'),('late_active','late_retry')]:
            xa=[readings[k][a] for k in keys];xb=[readings[k][b] for k in keys]
            result=paired([x['solved'] for x in xa],[x['solved'] for x in xb],tasks)
            result.update(held_lifts=[sum(v['lifted'] for v in x) for x in (xa,xb)],
                          motor_calls=[sum(v['calls'] for v in x) for x in (xa,xb)])
            effects[group][a+' vs '+b]=result
    output=dict(registered=digest(intent/'protocol.json'),weights=weights,primary_gate_lock=main_sha,option_gate_lock=option_sha,
                gate=router,source_tasks_with_positive_teaching=sorted(tasks_teaching),effects=effects,neutral=neutral,records=readings,files=hashes)
    save(root/'analysis/intent_check.json',output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('--main-sha',required=True);p.add_argument('--option-sha',required=True)
    a=p.parse_args();run(a.study,a.main_sha,a.option_sha)
