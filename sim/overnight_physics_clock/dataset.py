"""Shared causal input construction for recorded and live histories."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from mixer import HORIZONS,LAGS,V

def clean(x):
    import re
    return re.sub('[^a-z0-9 ]','',x.lower()).strip()

def partition(root):
    spec=json.loads((root/'protocol.json').read_text())
    return {s:[c for c in spec['cases'] if c['split']==s] for s in ('train','val','test')}

def read_ref(file):
    with np.load(file,allow_pickle=False) as f:
        return {k:f[k] for k in ('z','q','action','plans','cuts','language','rate','chosen','times')}

def source_demos(root,cases,nominal_hz=None):
    rate=float(nominal_hz if nominal_hz is not None else json.loads((root/'demo_timing.json').read_text())['demo_hz'])
    base=root/'demo_input'
    manifest=json.loads((base/'multichunk/cache/manifest.json').read_text())
    tasks=json.loads(Path('/workspace/aktok/tasks.json').read_text())
    names={clean(c['instruction']) for c in cases}
    with np.load('/workspace/aktok/text_clip.npz') as f:
        lang=[t[m.astype(bool)].mean(0) for t,m in zip(f['tokens'],f['mask'])]
    rows=[]
    for d in manifest['splits']['train']:
        task=d['task']
        if clean(tasks[str(task)]) not in names:continue
        with np.load(base/'encoder_v1c/features_all'/d['file']) as f:
            assert int(f['task_index'])==task
            rows.append(dict(z=f['trained'],q=f['state'],action=f['actions'],language=lang[task],
                             rate=rate,demo=d['file'],task=task))
    if not rows:raise ValueError('No source-matched demonstrations')
    return rows

def fit_scales(refs):
    z=np.concatenate([r['z'][::2] for r in refs]).astype('f')
    q=np.concatenate([r['q'] for r in refs]).astype('f')
    u=np.concatenate([r['action'] for r in refs]).astype('f')
    def stats(x):
        sd=x.std(0);return x.mean(0),sd.clip(max(.002,np.median(sd)*.08))
    zmu,zsd=stats(z);qmu,qsd=stats(q);umu,usd=stats(u)
    return dict(zmu=zmu,zsd=zsd,qmu=qmu,qsd=qsd,umu=umu,usd=usd)

def inputs(z,q,action,language,plan,t,rate,stats):
    ix=np.maximum(0,t+np.array(LAGS))
    prev=np.zeros((len(ix),7),'f')
    if np.any(ix>0):prev[ix>0]=np.asarray(action)[ix[ix>0]-1]
    v=(np.asarray(z)[ix].astype('f')-stats['zmu'])/stats['zsd']
    qp=(np.asarray(q)[ix]-stats['qmu'])/stats['qsd']
    a=(prev-stats['umu'])/stats['usd']
    p=(np.asarray(plan)-stats['umu'])/stats['usd']
    return v,np.c_[qp,a].astype('f'),(ix/float(rate)).astype('f'),np.asarray(language,'f'),p.astype('f')

def window(ref,t,stats):
    if 'plans' in ref:
        j=np.searchsorted(ref['cuts'],t,side='right')-1
        plan=ref['plans'][j]
    else:
        # Demonstrations supply the past applied controls, never an expert's future controls in the input.
        plan=np.tile(ref['action'][t-1] if t else np.zeros(7,'f'),(10,1))
    return inputs(ref['z'],ref['q'],ref['action'],ref['language'],plan,t,ref['rate'],stats)

def future(z,q,u,stats):
    z=np.asarray(z);q=np.asarray(q);n=min(len(z)-1,len(q)-1,len(u),16)
    if n<1:raise ValueError('Transition without a next state')
    actions=np.asarray(u)[np.minimum(np.arange(16),len(u)-1)]
    a=(actions-stats['umu'])/stats['usd']
    horizons=np.array(HORIZONS); ix=horizons.clip(max=n)
    dz=(z[ix].astype('f')-z[:1].astype('f'))/stats['zsd']
    dq=(q[ix]-q[:1])/stats['qsd']
    return a.astype('f'),np.c_[dz,dq].astype('f'),(horizons<=n).astype('f'),(np.arange(10)<len(u)).astype('f')

def forks(root,refmap,cases,stats):
    records=[]
    for case in cases:
        key=case['id'];ref=refmap[key]
        for t in ref['times'][ref['chosen']]:
            target=[];utility=[];solves=[];starts=[]
            for early in (0,1):
                with np.load(root/'forks'/f'{key}_at{t}_e{early}.npz',allow_pickle=False) as f:
                    target.append(future(f['z'],f['q'],f['action'],stats))
                    starts.append(str(f['start']));utility.append(float(f['utility']));solves.append(int(f['success']))
                    assert np.array_equal(f['z'][0],ref['z'][t]) and np.array_equal(f['q'][0],ref['q'][t])
            assert starts[0]==starts[1]
            records.append(dict(inputs=window(ref,int(t),stats),target=tuple(np.stack(v) for v in zip(*target)),
                diff=utility[1]-utility[0],terminal=solves[1]-solves[0],case=key,t=int(t),rate=float(ref['rate'])))
    return records
