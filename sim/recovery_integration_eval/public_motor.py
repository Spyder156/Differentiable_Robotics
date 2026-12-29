"""Audit the released public motor on the original 90 starts and rejoin transferred choices."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np
from common import read,save,digest,paired


def verify(root):
    for k in ('transfer','curvature','foundation_source'):assert (root/k/'decision_lock.json').is_file()
    rows=read(root/'analysis/native_test_cases.json')
    pri=read(root/'foundation/summary.json');pirec={x['id']:x for x in pri['rows']}
    raw={};total=0;costs=Counter();prefix={};cad=Counter();hs={}
    for r in rows:
        k=r['id'];record={}
        with np.load(root/'native/test/sealed'/(k+'_carry.npz')) as real:
            start=np.asarray([str(real[v][0]) for v in ('physics','front_hash','wrist_hash','q_hash')])
        for arm in ('carry10','carry5','early_retry10','late_retry10'):
            path=root/'foundation/results'/(k+'_'+arm+'.npz')
            with np.load(path) as f:
                assert str(f['id'])==k and str(f['initial'])==r['start'] and np.array_equal(f['initial_parts'].astype(str),start)
                n=int(f['steps']);fork=int(f['fork']);u=f['a'];cuts=f['launch'].astype(int);plans=f['plans']
                bound=n if fork<0 else fork
                seq=np.arange(bound)
                ix=np.searchsorted(cuts,seq,side='right')-1
                assert plans.shape==(len(cuts),10,7)
                assert np.array_equal(u[:bound],plans[ix,seq-cuts[ix]]),(k,arm)
                if arm=='carry10':base=dict(a=u,data={k:f[k] for k in ('physical','front','wrist_hash','qs')})
                if arm in ('early_retry10','late_retry10'):
                    assert np.array_equal(u[:bound],base['a'][:bound])
                    miss={j:int(np.sum(f[j][:bound+1]!=v[:bound+1])) for j,v in base['data'].items()}
                    prefix[(k,arm)]=miss
                record[arm]=int(f['success']);total+=bound;costs[arm]+=len(cuts);hs[path.name]=digest(path)
                assert record[arm]==pirec[k]['goals'][arm]
                if arm.startswith('carry'):assert cuts.tolist()==list(range(0,n,int(arm[5:])))
        raw[k]=dict(act={a:int(r['arms'][a]['success']) for a in ('carry','early_retry','late_retry')},
                    pi={a:record[a+'10'] for a in ('carry','early_retry','late_retry')},fixed5=record['carry5'])
        for step in ['early','late']:
            cad[step]+=pirec[k]['act_'+step]==pirec[k]['pi_'+step]
    source=read(root/'foundation_source/summary.json');transfer=read(root/'transfer/summary.json')
    for r in source['rows']:
        for name,c in r['choices'].items():
            assert r['goals'][name]==raw[r['id']]['pi'][c.removesuffix('10')]
    trans={}
    for motor,d in transfer['results'].items():
        ids=[r['id'] for r in d['rows']];assert set(ids)==set(raw) and len(ids)==90
        t=[r['task'] for r in d['rows']]
        outcomes={k:[] for k in d['rows'][0]['choices']};calls=Counter()
        for r in d['rows']:
            for gate,choice in r['choices'].items():
                val=raw[r['id']][motor][choice];assert val==r['goals'][gate]
                outcomes[gate].append(val);calls[gate]+=choice!='carry'
        trans[motor]=dict(goals={k:sum(v) for k,v in outcomes.items()},interventions=dict(calls),
            comparisons={src:paired(outcomes[src+'_signed'],outcomes[src+'_direct'],t) for src in ('act','pi')})
    complete={k:sum(v['pi'][k]for v in raw.values()) for k in ['carry','early_retry','late_retry']}
    receipt=dict(release_locks={a:digest(root/a/'decision_lock.json') for a in ('transfer','curvature','foundation_source')},files=hs,cases=len(raw),
      matched_all_four_reset_signals=len(raw),reconstructed_public_motor_commands=total,ordinary=complete,fixed5=sum(v['fixed5'] for v in raw.values()),
      common_trigger_tick_by_stage=dict(cad),within_public_prefix_differences={s:sum(v[s] for v in prefix.values()) for s in ('physical','front','wrist_hash','qs')},
      calls=dict(costs),fingers=source['panels']['all']['goals'],cross_training=trans)
    save(root/'analysis/public_foundation_release.json',receipt)
    print(complete,dict(cad),total,receipt['within_public_prefix_differences'])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
