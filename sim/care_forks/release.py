"""Validate all real sensory, plan and actuator prefixes; release causal inputs apart from full goals."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from study import ROOT,ARMS,HERE,digest,record,SSH,REMOTE
sys.path.insert(0,str(HERE.parent/'care_pacing'))
from phase import advance
sys.path.pop(0)

FIELDS=('front','wrist','sensor_q','sensor_prev','language','held','age','fork_phase','path','delta','axis','mixed','bend','signed','margin','rank')
SMALL=tuple(k for k in FIELDS if k not in ('front','wrist'))
PREFIX=('physics','front_hash','wrist_hash','q','a','prev','proposal','launch')
META=('id','suite','task','layout','split','scene','stratum','exposure','seek')


def check(z,case,arm,lock):
    assert str(z['lock'])==lock and str(z['arm'])==arm and str(z['id'])==case['id']
    n=int(z['steps']);fork=int(z['fork']);times=np.arange(n);plan=z['proposal'];launch=z['launch'];a=z['a'];previous=z['prev']
    assert len(a)==n and len(z['q'])==len(z['clauses'])==n+1
    assert np.array_equal(a[:-1],previous[1:]) and (previous[0]==0).all()
    assert int(z['goal'])==int(z['clauses'][-1].all())
    expected=set(range(0,n,10))
    extra=fork if arm=='refresh_now' else fork+4 if arm in ('normal_refresh','hold_refresh')else None
    if fork>=0 and extra is not None and extra<n:expected.add(extra)
    assert np.array_equal(sorted(expected),launch)
    sped=np.ones(n);changed=np.arange(max(fork,0),min(fork+4,n))if fork>=0 else []
    if arm in ('slow','hold','hold_refresh'):sped[changed]=.5 if arm=='slow'else 0.
    assert np.array_equal(sped,z['advance'])
    phase=z['phase'];pi=np.searchsorted(launch,times,side='right')-1
    assert (phase[launch]==0).all()
    continuation=~np.isin(times,launch)
    assert np.array_equal(phase[continuation],(np.roll(phase+sped,1))[continuation])
    simple=(phase==phase.astype(int))&(sped==1)
    assert np.array_equal(a[simple],plan[pi[simple],phase[simple].astype(int)])
    for t in np.flatnonzero(~simple):assert np.array_equal(a[t],advance(plan[pi[t]],phase[t],sped[t],previous[t])[0])
    if fork>=0:
        assert len(z['physics'])==fork+1 and int(z['age'])==fork%10 and 3<=int(z['age'])<=5
        assert np.array_equal(z['sensor_q'],z['q'][fork-11:fork+1]) and np.array_equal(z['sensor_prev'],previous[fork-11:fork+1])
        assert z['front'].shape==z['wrist'].shape==(12,56,56,3)
        assert np.allclose(np.linalg.norm(z['delta']),z['bend'],atol=1e-5) and np.allclose(z['delta']@z['axis'],z['signed'],atol=1e-5)
    return dict(goal=int(z['goal']),steps=n,queries=len(launch),fork=fork,reason=str(z['reason']))


def pref(z,t):
    a=z['launch'];return {k:(z[k][a<t] if k in ('launch','proposal')else z[k][:t+(k in ('physics','front_hash','wrist_hash','q','prev'))]) for k in PREFIX}


def write_npz(path,vals):
    tmp=path.with_suffix('.part')
    with tmp.open('wb')as f:np.savez_compressed(f,**vals)
    os.replace(tmp,path)


def release(split,complete=True):
    base=ROOT/split;out=base/'release';out.mkdir(exist_ok=True,parents=True)
    roster=[c for c in json.loads((ROOT/'roster.json').read_text())if c['split']==split];lock=digest(ROOT/'registration.json')
    wire={r['name']:r for r in (json.loads(l) for l in (base/'transport.jsonl').read_text().splitlines())}
    rows=[];data=[];rewards=[]
    for c in roster:
        files=[base/'branches'/(c['id']+'_'+a+'.npz')for a in ARMS]
        if not all(str(p.relative_to(base)) in wire for p in files):
            if complete:raise ValueError('Incomplete candidate '+c['id'])
            continue
        metrics=[];ds={};bank=None
        for arm,file in zip(ARMS,files):
            assert digest(file)==wire[str(file.relative_to(base))]['sha']
            with np.load(file)as z:
                m=check(z,c,arm,lock);metrics.append(m)
                t=m['fork'] if m['fork']>=0 else m['steps']
                observed=pref(z,t)
                if bank is None:
                    bank=observed
                    sensor={k:z[k].copy()for k in FIELDS}if m['fork']>=0 else {}
                else:
                    different=[k for k in PREFIX if not np.array_equal(bank[k],observed[k])]
                    if sensor and m['fork']>=0:
                        different+=['sensor/'+k for k in FIELDS if not np.array_equal(sensor[k],z[k])]
                    if m['fork']!=metrics[0]['fork']:different.append('fork_tick')
                    if different:ds[arm]=different
        y=[r['goal']for r in metrics];r=dict(**c,fork=metrics[0]['fork'],reason=metrics[0]['reason'],goals=y,
                steps=[m['steps']for m in metrics],calls=[m['queries']for m in metrics],strict=not ds and bool(sensor),prefix_differences=ds)
        rows.append(r)
        if r['strict']:
            data.append(dict(**sensor,**{k:c[k]for k in META},fork=r['fork']));rewards.append(y)
    if not rows:return
    record(out/'cases.json',rows)
    if data:
        vals={k:np.stack([v[k]for v in data])for k in data[0]}
        write_npz(out/'sensor.npz',vals)
        write_npz(out/'compact.npz',{k:v for k,v in vals.items()if k not in ('front','wrist')})
        write_npz(out/'rewards.npz',dict(ids=vals['id'],arms=np.asarray(ARMS),goals=np.asarray(rewards,dtype='i1'),
            steps=np.asarray([r['steps']for r in rows if r['strict']]),calls=np.asarray([r['calls']for r in rows if r['strict']])))
    summary=dict(registered=len(roster),complete=len(rows),strict=len(data),reached=sum(r['fork']>=0 for r in rows),fallback=sum(r['reason']=='fallback'for r in rows),
       goals=np.sum([r['goals']for r in rows],0).tolist(),native_controls=np.sum([r['steps']for r in rows],0).tolist(),
       paid_queries=np.sum([r['calls']for r in rows],0).tolist(),arms=list(ARMS),distinct_any=sum(len(set(r['goals']))>1 for r in rows if r['strict']),
       gains_vs_normal={a:sum(r['goals'][j]>r['goals'][0]for r in rows if r['strict'])for j,a in enumerate(ARMS)},
       losses_vs_normal={a:sum(r['goals'][j]<r['goals'][0]for r in rows if r['strict'])for j,a in enumerate(ARMS)},
       registration=lock,files={p.name:digest(p)for p in [out/'cases.json',out/'sensor.npz',out/'compact.npz',out/'rewards.npz']if p.is_file()})
    record(out/('verified.json'if complete else'progress.json'),summary)
    if complete and split in ('fit','validation'):
        import subprocess
        # Compact causal tensors are small enough for the shared RAM-backed study directory.
        for n in ('compact.npz','rewards.npz','verified.json'):
            p=out/n;dest=f'{REMOTE}/release/{split}/{n}';cmd=f'mkdir -p {REMOTE}/release/{split} && cat > {dest}.tmp && test "$(sha256sum {dest}.tmp | cut -d" " -f1)" = {digest(p)} && mv {dest}.tmp {dest}'
            with p.open('rb')as f:subprocess.run(SSH+[cmd],stdin=f,check=True)
    print(split,summary['complete'],summary['strict'],summary['distinct_any'],summary['goals'],flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('--partial',action='store_true');a=p.parse_args()
    if a.split=='test':
        import time
        # Native ground truth is off-limits until both independent sets of choices are immutable.
        marker=ROOT.parent/'pacing/heldout_fork_choice_lock.json'
        while not marker.exists():time.sleep(10)
        gate=json.loads(marker.read_text());blind=ROOT/'test/blind'
        assert gate['blind_sensor_sha256']==digest(blind/'compact.npz')
        assert gate['observed_manifest_sha256']==digest(blind/'observed.json')
        own=json.loads((ROOT/'fits/decision_lock.json').read_text())
        assert own['scores']==digest(ROOT/'fits/test_predictions.npz')
        with np.load(blind/'compact.npz')as seen,np.load(ROOT/'fits/test_predictions.npz')as choices:
            assert np.array_equal(seen['id'],choices['ids']), 'Independent sealed input roster differs'
    release(a.split,not a.partial)
