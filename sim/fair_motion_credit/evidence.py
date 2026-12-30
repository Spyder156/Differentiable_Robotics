"""Cross-check native plan execution and separate sensor-only records from sealed returns."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import ROOT, digest, record

SENSORS=('front','wrist','sensor_q','sensor_prev','language','held','age')


def validate(path,case,arm,lock,with_outcome):
    with np.load(path) as z:
        assert str(z['case'])==case['id'] and str(z['scene'])==case['scene'] and str(z['arm'])==arm
        assert str(z['actor'])==lock['actor'] and str(z['protocol'])==lock['protocol']
        n=int(z['steps']);h=int(z['horizon']);ft=int(z['fork']);later=int(z['delay'])
        origin=case['origin'];launch=z['launch'];traj=z['a'];nominal=z['nominal'];q=z['q']
        assert traj.shape==nominal.shape==(n,7) and q.shape==(n+1,8) and len(z['front_hash'])==n+1==len(z['wrist_hash'])
        assert np.array_equal(z['prev'][1:],traj[:-1]) and not np.any(z['prev'][0])
        assert np.all(np.diff(launch)>=3) and np.all(np.diff(launch)<=20) and launch[0]==0
        ix=np.searchsorted(launch,np.arange(n),side='right')-1
        assert np.array_equal(nominal,z['proposal'][ix,np.arange(n)-launch[ix]])
        applied=nominal.copy()
        if case['stratum']=='pulse':
            delta=case['pulse_sign']*.28;axis=case['pulse_axis'];sl=slice(max(0,origin-4),origin)
            applied[sl,axis]=np.clip(applied[sl,axis]+delta,-1.,1.)
        assert np.array_equal(traj,applied)
        if ft>=0:
            assert 3<=ft-origin<=17 and later==origin+min(20,ft-origin+case['defer'])
            actual=ft if arm=='now' else later
            schedule=list(range(0,min(origin+1,n),10))+([actual] if actual<n else [])+list(range(later+10,n,10))
            assert np.array_equal(launch,schedule),(case['id'],arm,launch,schedule)
            assert len(z['physics'])==ft+1 and z['front'].shape==z['wrist'].shape==(12,56,56,3)
            assert np.array_equal(z['sensor_q'],q[ft-11:ft+1]) and np.array_equal(z['sensor_prev'],z['prev'][ft-11:ft+1])
            assert int(z['age'])==ft-origin and np.array_equal(z['held'],z['proposal'][np.flatnonzero(launch==origin)[0]])
        else:
            assert len(z['physics'])==n+1 and np.array_equal(launch,np.arange(0,min(origin+1,n),10))
        sh=set(z['shadow_ticks'].tolist())
        assert len(sh)==len(z['shadow_disagreement'])==int(z['shadow_count'])
        assert len(set(launch.tolist())|sh)==int(z['unique_decoder_forwards'])
        out=dict(fork=ft,delay=later,steps=n,horizon=h,calls=len(launch),shadows=len(sh),unique=int(z['unique_decoder_forwards']),
                 start=tuple(str(z[k][0]) for k in ('physics','front_hash','wrist_hash')),reason=str(z['reason']))
        if with_outcome:
            y=int(z['goal']);clauses=z['clauses'];assert y==int(clauses[-1].all())
            assert np.isclose(float(z['fast_goal']),y*(1-.25*n/h),atol=1e-9)
            out.update(goal=y,fast=float(z['fast_goal']),final_clauses=float(clauses[-1].mean()),max_clauses=float(clauses.mean(1).max()))
        return out


def matched(a,b,ft,gt):
    with np.load(a) as x,np.load(b) as y:
        t=min(ft,gt) if min(ft,gt)>=0 else min(len(x['a']),len(y['a']))
        physics=min(len(x['physics']),len(y['physics']),t+1)
        diffs={k:int(np.count_nonzero(x[k][:t+1]!=y[k][:t+1])) for k in ('front_hash','wrist_hash')}
        diffs['physics']=int(np.count_nonzero(x['physics'][:physics]!=y['physics'][:physics]))
        diffs['q']=int(np.any(x['q'][:t+1]!=y['q'][:t+1],axis=1).sum())
        diffs['a']=int(np.any(x['a'][:t]!=y['a'][:t],axis=1).sum())
        diffs['fork']=int(ft!=gt)
        if ft==gt and ft>=0:
            for k in SENSORS:
                diffs[k+'_at_fork']=int(np.count_nonzero(x[k]!=y[k]))
        return t,diffs


def summary(rows):
    groups={}
    bins=dict(all=rows,fit=[r for r in rows if r['split']=='fit'],validation=[r for r in rows if r['split']=='validation'],
              heldout_long=[r for r in rows if r['suite']=='10'],familiar=[r for r in rows if r['suite']!='10'])
    bins.update({stratum:[r for r in rows if r['stratum']==stratum] for stratum in ('uniform','disagreement','pulse')})
    for k,rs in bins.items():
        if not rs:continue
        counts=Counter(tuple(r['goals']) for r in rs)
        groups[k]=dict(n=len(rs),strict=sum(r['eligible'] for r in rs),no_fork=sum(r['fork']<0 for r in rs),
            matched=sum(r['exact'] for r in rs),now_only=counts[1,0],later_only=counts[0,1],
            both=counts[1,1],neither=counts[0,0],now=counts[1,0]+counts[1,1],wait=counts[0,1]+counts[1,1],
            instructions=len({(r['suite'],r['task']) for r in rs}),scenes=len({r['scene'] for r in rs}),
            controls=[sum(r['steps'][j] for r in rs) for j in (0,1)],issued=[sum(r['calls'][j] for r in rs) for j in (0,1)],
            shadow=[sum(r['shadows'][j] for r in rs) for j in (0,1)],unique_decoder=[sum(r['unique'][j] for r in rs) for j in (0,1)])
    return groups


def export(a):
    folder=a.root/a.phase
    rows=json.loads((folder/'roster.json').read_text());lock=json.loads((folder/'source_lock.json').read_text())
    if getattr(a,'progress',None):
        assert a.phase=='source' and 1<=a.progress<=5
        rows=[r for r in rows if r['wave']<=a.progress]
    transport={r['name']:r for r in (json.loads(l) for l in (folder/'transport.jsonl').read_text().splitlines())}
    release=a.phase!='heldout' or a.release
    if a.phase=='heldout' and release:
        external=a.root.parent/'curvature_credit/heldout/decision_lock.json'
        assert external.is_file(),'Wait for the independently trained immutable-cutter sensor-only decision lock'
        extra=a.root.parent/'curvature_credit_240'
        if (extra/'model_lock.json').is_file():
            import time
            # Runs in the separate grading process. Sensor-only scoring and live robot deployment remain free to proceed.
            while not (extra/'heldout/decision_lock.json').is_file():time.sleep(2)
        for name in ('decisions.json','decision_lock.json'):assert (a.root/'models'/name).is_file()
        assert json.loads((a.root/'models/decision_lock.json').read_text())['choices']==digest(a.root/'models/decisions.json')
    complete=[r for r in rows if all((folder/'branches'/(r['id']+'_'+k+'.npz')).exists() for k in ('now','wait'))]
    if a.complete:assert len(complete)==len(rows),(len(complete),len(rows))
    result=[];sensors=[];targets=[];film=[]
    for r in complete:
        files=[folder/'branches'/(r['id']+'_'+arm+'.npz') for arm in ('now','wait')]
        for p in files:
            w=transport[str(p.relative_to(folder))];assert w['size']==p.stat().st_size and digest(p)==w['sha']
        paths=[validate(p,r,k,lock,release) for k,p in zip(('now','wait'),files)]
        n,diffs=matched(*files,paths[0]['fork'],paths[1]['fork'])
        exact=not any(diffs.values())
        t=paths[0]['fork'];eligible=exact and t>=0
        base=dict(**r,fork=t,wait_fork=paths[1]['fork'],later=paths[0]['delay'],reason=paths[0]['reason'],
                  exact=exact,eligible=eligible,diffs={k:v for k,v in diffs.items() if v},prefix_controls=n)
        if release:
            for dest,key in [('goals','goal'),('fast','fast'),('steps','steps'),('calls','calls'),('shadows','shadows'),('unique','unique'),('clause_fraction','final_clauses')]:
                base[dest]=[p[key] for p in paths]
            if exact and t<0:assert len(set(base['goals']))==len(set(base['steps']))==1
        result.append(base)
        if eligible:
            with np.load(files[0]) as z:
                s={k:z[k].copy() for k in SENSORS};s.update(id=r['id'],scene=r['scene'],split=r['split'],suite=r['suite'],stratum=r['stratum'])
                sensors.append(s)
            if release:targets.append([*base['goals'],*base['fast']])
        if release and r['split']=='validation' and r['stratum']=='uniform':
            with np.load(files[0]) as z:assert len(z['tape_front'])==len(z['a'])==len(z['tape_wrist'])
            film.append(dict(id=r['id'],file=str(files[0].relative_to(a.root)),sha256=digest(files[0]),steps=paths[0]['steps']))
    directory=folder/('release' if release else 'observed') if not getattr(a,'progress',None) else folder/'checkpoints'/f'wave{a.progress}'
    directory.mkdir(parents=True,exist_ok=True)
    receipt=directory/'verified.json'
    if a.complete and receipt.exists():
        old=json.loads(receipt.read_text());assert old['pairs']==len(result)
    if sensors:
        dest=directory/'sensor.npz';tmp=directory/'sensor.tmp'
        with tmp.open('wb') as stream:np.savez_compressed(stream,**{k:np.stack([s[k] for s in sensors]) for k in sensors[0]})
        tmp.replace(dest)
    if release:
        dest=directory/'rewards.npz';tmp=directory/'rewards.tmp'
        with tmp.open('wb') as stream:np.savez_compressed(stream,ids=np.asarray([s['id'] for s in sensors]),reward=np.asarray(targets,dtype='f'))
        tmp.replace(dest)
    record(directory/'cases.json',result)
    if film:record(directory/'rate_tapes.json',film)
    stats=summary(result) if release else None
    if stats:record(directory/'summary.json',stats)
    record(receipt,dict(pairs=len(result),configured=len(rows),eligible=len(sensors),source_lock=digest(folder/'source_lock.json'),
                        files={p.name:digest(p) for p in sorted(directory.iterdir()) if p.is_file() and p!=receipt}))
    print(a.phase,len(result),'pairs',len(sensors),'strict',stats['all'] if stats else 'blinded')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--phase',choices=('source','smoke','heldout'),required=True)
    p.add_argument('--progress',type=int);p.add_argument('--complete',action='store_true');p.add_argument('--release',action='store_true');export(p.parse_args())
