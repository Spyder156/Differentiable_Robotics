"""Isolate a fresh observation from replaying the start of the existing proposal."""
import argparse
from pathlib import Path
import numpy as np
from common import read,digest,paired,save


def score(root,approved):
    assert approved and digest(root/'model/gates/decision_lock.json')==approved
    c=read(root/'native/controls_protocol.json');selected=c['stale_cases'];assert len(selected)==len(set(selected))==45
    base=root/'native/test';main={r['id']:r for r in read(root/'analysis/native_test_cases.json')}
    all_rows={};panels={}
    for stage in ('early','late'):
        result=[]
        for key in selected:
            source=base/'sealed'/(key+'_carry.npz');p=base/'stale'/(key+'_'+stage+'_stale.npz')
            with np.load(source) as z,np.load(p) as v:
                assert str(v['id'])==key and str(v['initial'])==str(z['initial']) and bool(v['initial_matches'])
                fork=int(v['fork']);n=len(v['a']);action=v['a'];launch=v['launch'].astype(int);proposal=v['proposal']
                assert str(v['actor_sha256'])==str(z['actor_sha256'])
                span=fork if fork>=0 else min(n,len(z['a']))
                for k in ('physics','q_hash','truth_grasp','truth_clauses'):
                    assert np.array_equal(v[k][:span+1],z[k][:span+1]),(key,stage,k)
                assert np.array_equal(z['a'][:span],action[:span])
                ix=np.searchsorted(launch,np.arange(n),side='right')-1
                assert np.array_equal(action,proposal[ix,np.arange(n)-launch[ix]])
                if fork>=0:
                    src=z['proposal'][np.flatnonzero(z['launch']==fork-5).item()]
                    copied=proposal[np.flatnonzero(launch==fork).item()]
                    assert np.array_equal(copied,src)
                extra=float(v['old_history_reissue_max_abs']) if fork>=0 else None
                r=main[key]
                result.append(dict(id=key,task=r['task'],mode=r['mode'],init=r['init'],heldout=r['heldout'],fork=fork,
                    stale=bool(v['success']),fresh=r['arms'][stage+'_refresh']['success'],carry=r['arms']['carry']['success'],
                    fresh_calls=r['arms'][stage+'_refresh']['calls'],stale_calls=len(launch),carry_calls=r['arms']['carry']['calls'],steps=n,reissued_max_absolute_error=extra,
                    prefix_control_count=span,wrist_changed_ticks=int(np.sum(v['wrist_hash'][:span+1]!=z['wrist_hash'][:span+1])),
                    front_changed_ticks=int(np.sum(v['front_hash'][:span+1]!=z['front_hash'][:span+1])),source=digest(p)))
        all_rows[stage]=result
        contrasts={};subsets={'all':result,'withheld':[r for r in result if r['heldout']],'represented':[r for r in result if not r['heldout']]}
        for name,rows in subsets.items():
            contrasts[name]={a+' vs '+b:paired([r[a] for r in rows],[r[b] for r in rows],[r['task'] for r in rows])
                for a,b in [('fresh','stale'),('stale','carry'),('fresh','carry')]}
        panels[stage]=dict(groups=contrasts,matched_prefix_controls=sum(r['prefix_control_count'] for r in result),
                           actual_queries={k:sum(r[k+'_calls'] for r in result) for k in ('carry','fresh','stale')},
                           reissued_max_abs=max(r['reissued_max_absolute_error'] or 0. for r in result),
                           exterior_prefix_changed_ticks=sum(r['front_changed_ticks'] for r in result),wrist_prefix_changed_ticks=sum(r['wrist_changed_ticks'] for r in result))
    save(root/'analysis/stale_control.json',dict(protocol_sha=digest(root/'native/controls_protocol.json'),gate_lock=approved,panels=panels,rows=all_rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--gate-sha',required=True);a=p.parse_args();score(a.root,a.gate_sha)
