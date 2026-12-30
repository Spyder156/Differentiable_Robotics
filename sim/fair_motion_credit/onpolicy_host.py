"""Dispatch and independently verify actual on-policy forks, balanced by their originating clock."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np
from evidence import matched,SENSORS
from dispatch import ROOT,REMOTE,INPUTS,REPO,SSH,command,pack
from protocol import digest,record


def share_source_slot():
    """Leave the three source physics engines closed during a bounded shared-device fit."""
    import time
    out=ROOT/'onpolicy'
    request=out/'memory_handoff.request.json'
    if not request.is_file():
        return
    opened=out/'memory_handoff.open.json'
    if not opened.exists():
        record(opened,dict(unix=time.time(),request=digest(request)),True)
    start=json.loads(opened.read_text())['unix']
    duration=int(json.loads(request.read_text())['maximum_seconds'])
    assert 0<=duration<=1080
    released=out/'memory_handoff.released.json'
    while not released.exists() and time.time()<start+duration:
        time.sleep(3)
    record(out/'memory_handoff.closed.json',dict(seconds=round(time.time()-start,1),
           reason='fitter released GPU' if released.is_file() else 'bounded slot expired'))


def collect(width,port,out=None,parent=None,donor_paths=None,extra=None,entry='onpolicy_collect.py',remote_name='onpolicy',limit_seconds=None):
    out=ROOT/'onpolicy' if out is None else out
    roster=json.loads((out/'source_cases.json').read_text());lock=out/'collection_lock.json'
    if parent is None:
        parent=json.loads((ROOT/'source/source_lock.json').read_text())['actor']
    if donor_paths is None:
        original=json.loads((ROOT/'models/weights_lock.json').read_text())
        donor_paths={k:ROOT/'models'/f'joint_binary_{k}_11.pt' for k in ('direct','turn')}
        for k,path in donor_paths.items():
            assert digest(path)==original['models'][path.stem]
    models={k:digest(path) for k,path in donor_paths.items()}
    code={n:(ROOT/'source/producer'/n).read_bytes() for n in ('pixel_model.py','prior_actor.py','collect.py')}
    code['onpolicy_collect.py']=(Path(__file__).with_name('onpolicy_collect.py')).read_bytes()
    if extra:
        code.update(extra)
    record(lock,dict(weights=models,motor=parent,inputs=digest(out/'registration.json'),code={k:hashlib.sha256(v).hexdigest() for k,v in code.items()}),True)
    done={p.stem for p in (out/'branches').glob('*.npz')}
    pending=[dict(case=c,arm=a) for c in roster for a in ('now','wait') if c['id']+'_'+a not in done]
    pending=pending[:80]
    if not pending:return
    config=dict(jobs=pending,weights=models,lock=digest(lock))
    remote=REMOTE+'/'+remote_name;command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(code))
    allowed={'branches/'+j['case']['id']+'_'+j['arm']+'.npz' for j in pending}
    (out/'branches').mkdir(exist_ok=True)
    timeout='' if limit_seconds is None else f'timeout -k 2 {max(1,int(limit_seconds))} '
    with (out/'native.log').open('ab',buffering=0) as log,subprocess.Popen(SSH+[f'cd {remote} && export PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && {timeout}python -u {entry} --inputs {INPUTS} --parent {REMOTE}/motor_{parent[:16]}.pt --width {width} --port {port}'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as proc:
        proc.stdin.write((json.dumps(config)+'\n').encode())
        for k,h in models.items():
            p=donor_paths[k];assert digest(p)==h
            proc.stdin.write(struct.pack('>Q',p.stat().st_size));proc.stdin.write(p.read_bytes())
        proc.stdin.flush()
        while line:=proc.stdout.readline():
            meta=json.loads(line);key=meta['name'];assert key in allowed and 0<meta['size']<50_000_000
            data=proc.stdout.read(meta['size']);assert hashlib.sha256(data).hexdigest()==meta['sha']
            p=out/key;tmp=p.with_suffix('.partial')
            with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            tmp.replace(p)
            with (out/'transport.jsonl').open('a') as journal:journal.write(json.dumps(meta)+'\n')
            proc.stdin.write((meta['sha']+'\n').encode());proc.stdin.flush();allowed.remove(key)
        status=proc.wait()
        if status:raise RuntimeError(f"Native fork process exited with status {status}")
        assert not allowed
    return True


def validate(z,case,arm,lock):
    assert str(z['lock'])==lock and str(z['id'])==case['id'] and str(z['arm'])==arm
    a=z['a'];n=len(a);calls=z['launch'];t=np.arange(n)
    ix=np.searchsorted(calls,t,side='right')-1;ages=t-calls[ix]
    assert calls[0]==0 and np.array_equal(a,z['proposal'][ix,ages]) and np.array_equal(z['prev'][1:],a[:-1])
    assert len(z['q'])==n+1 and len(z['pre_age'])==n and ages.max()<20
    pre=np.r_[0,ages[:-1]+1];assert np.array_equal(pre,z['pre_age'])
    score=z[case['donor']];alt=z['direct' if case['donor']=='turn' else 'turn']
    legal=(pre>=3)&(pre<20);assert np.isfinite(score[legal]).all() and np.isnan(score[~legal]).all()
    triggers={'near_threshold':np.abs(score)<=.60,'own_refresh':score>0,'policy_disagreement':(score>0)!=(alt>0)}
    probe=(t>=case['seek_from'])&(pre>=3)&(pre<=17)
    admissions=np.flatnonzero(probe&(triggers[case['stratum']]|(t>=case['seek_from']+case['fallback_after'])))
    fork=int(z['fork']);want=int(admissions[0]) if len(admissions) else -1;assert fork==want
    flags=(pre==20)|(score>0);flags[0]=True
    if fork>=0:
        assert int(z['origin'])==fork-int(z['age'])
        assert int(z['age'])==int(pre[fork])
        delay=int(z['delay']);assert delay==fork+min(case['defer'],20-pre[fork])
        flags[fork:delay+3]=False;chosen=fork if arm=='now' else delay
        if chosen<n:flags[chosen]=True
        assert np.array_equal(z['held'],z['proposal'][np.flatnonzero(calls==int(z['origin']))[0]])
    assert np.array_equal(calls,np.flatnonzero(flags))
    y=int(z['goal']);assert y==int(z['clauses'][-1].all())
    return dict(y=y,steps=n,calls=len(calls),fork=fork,delay=int(z['delay']),
                age=int(z['age']) if fork>=0 else None,reason=str(z['reason']))


def verify(base=None):
    base=ROOT/'onpolicy' if base is None else base
    out=base/'release';out.mkdir(exist_ok=True)
    rows=json.loads((base/'source_cases.json').read_text());lock=digest(base/'collection_lock.json')
    wire={r['name']:r for r in (json.loads(l) for l in (base/'transport.jsonl').read_text().splitlines())}
    checked=[];banks={}
    for c in rows:
        paths=[base/'branches'/(c['id']+'_'+a+'.npz') for a in ('now','wait')];branches=[]
        for path,arm in zip(paths,('now','wait')):
            assert digest(path)==wire[str(path.relative_to(base))]['sha']
            with np.load(path) as z:branches.append(validate(z,c,arm,lock))
        now,later=branches
        pre,diff=matched(*paths,now['fork'],later['fork'])
        exact=not any(diff.values());strict=exact and now['fork']>=0
        r=dict(**c,exact=exact,eligible=strict,fork=now['fork'],later=now['delay'],age=now['age'],reason=now['reason'],goals=[b['y'] for b in branches],
               calls=[b['calls'] for b in branches],steps=[b['steps']for b in branches],diffs={k:v for k,v in diff.items() if v})
        checked.append(r)
        if strict:
            with np.load(paths[0]) as z:
                banks[c['id']]={k:z[k].copy() for k in SENSORS}
    admissible=Counter(r['scene'] for r in checked if r['eligible'])
    balanced=[r for r in checked if admissible[r['scene']]==2];assert len(balanced)%2==0
    sens=[];rew=[]
    for r in balanced:
        s=dict(banks[r['id']],**{k:r[k] for k in ('id','scene','suite','stratum','split','donor')});sens.append(s)
        rew.append(r['goals']+r['goals'])
    for name,fields in [('sensor',{k:np.stack([v[k] for v in sens]) for k in sens[0]}),
                        ('rewards',dict(ids=np.array([r['id']for r in balanced]),reward=np.asarray(rew,dtype='f')))]:
        tmp=out/(name+'.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**fields)
        tmp.replace(out/(name+'.npz'))
    record(out/'cases.json',checked);groups={}
    for split in ('fit','validation'):
        for donor in ('direct','turn'):
            rs=[r for r in balanced if r['split']==split and r['donor']==donor];y=np.asarray([r['goals']for r in rs]).reshape(-1,2)
            groups[split+'/'+donor]=dict(n=len(rs),early_only=int((y[:,0]>y[:,1]).sum()),wait_only=int((y[:,1]>y[:,0]).sum()),
                                          early=int(y[:,0].sum()),wait=int(y[:,1].sum()))
    from grade import interval
    frequencies={}
    for split in ('fit','validation'):
        for donor in ('direct','turn'):
            for requested in ('near_threshold','own_refresh','policy_disagreement'):
                source=[r for r in checked if (r['split'],r['donor'],r['stratum'])==(split,donor,requested)]
                kept=[r for r in source if admissible[r['scene']]==2]
                delta=np.array([r['goals'][0]-r['goals'][1] for r in kept],dtype=int)
                labels=[r['suite']+'/'+str(r['task']) for r in kept]
                frequencies['/'.join((split,donor,requested))]=dict(
                    enrolled=len(source),reached=sum(r['fork']>=0 for r in source),
                    actual_requested=sum(r['reason']==requested for r in source),fallback=sum(r['reason']=='fallback' for r in source),
                    eligible=sum(r['eligible'] for r in source),both_donors_supported=len(kept),
                    earlier_only=int((delta>0).sum()),defer_only=int((delta<0).sum()),
                    discordance_interval_pp=interval(np.abs(delta),labels),signed_interval_pp=interval(delta,labels),
                    decision_ages=dict(Counter(r['age'] for r in kept)),
                    paid_plans=[sum(r['calls'][i] for r in kept) for i in range(2)],
                    actual_controls=[sum(r['steps'][i] for r in kept) for i in range(2)])
    balanced_delta=np.array([r['goals'][0]-r['goals'][1] for r in balanced])
    record(out/'admission.json',dict(groups=frequencies,
        paired_notification='Two origin histories from the same scene count as paired only if both produced exactly repeatable reached counterfactuals. Intervals resample complete instructions, retaining repeated layouts and donor policies.',
        supported=len(balanced),informative=int((balanced_delta!=0).sum()),
        discordance_interval_pp=interval(np.abs(balanced_delta),[r['suite']+'/'+str(r['task']) for r in balanced])))
    record(out/'verified.json',dict(enrolled=len(checked),strict=len(banks),balanced=len(balanced),calls=sum(sum(r['calls']) for r in checked),
        applied=sum(sum(r['steps']) for r in checked),support=groups,lock=lock,files={n:digest(out/n) for n in ('sensor.npz','rewards.npz','cases.json','admission.json')}))
    print(out/'verified.json',groups)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=3);p.add_argument('--port',type=int,default=27840)
    p.add_argument('--verify-only',action='store_true');args=p.parse_args()
    if not args.verify_only:
        share_source_slot()
        from resume import native_loop
        native_loop(lambda opt:collect(opt.width,opt.port),args,ROOT/'onpolicy')
    verify()
