"""Hold deployed planning at six controls to separate geometric and direct training."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json
import os
import sys
import time
import numpy as np
import torch
from native import Camera, observe_trial, atomic_json
from native_joint import store
from paths import PhysicalActor
from native_time import TimedControl
from protocol_time import sha

def load(path):
    return json.loads(path.read_text())

def register(base):
    root=base/'direct_fixed'
    for folder in ('logs','locks','native/fresh','native/main'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    fresh=base/'fresh_replication/protocol.json';main=base/'protocol.json'
    cases={'fresh':load(fresh)['cases'],'main':load(main)['cases']}
    spec=dict(cases=cases,seeds=[11,22,33],mode='physical_direct',rule='fixed',native_per_cohort={'fresh':120,'main':240},
              trigger='After the first main motor-vs-clock decomposition and the metadata correction for the fresh roster; before any new direct-fixed outcome. Includes all 40 fresh-registered cases (35 strict) and both original 80 starts, same three frozen direct training fits, same worker and identical six-control schedule. No refits or threshold selection.',
              measurements='Official complete native goal; true native named sustained 25mm grasp and lift among eligible trials; raw steps, planner calls, task-paired interval resampling whole instruction identities, seed and familiar/unseen splits. Compare geometric and direct training and direct versus fixed training at one common fixed-six deployment. Main additionally tests adaptive direct versus its own fixed-six motor. Keep any pairing discrepancies and report exact-start/common-prefix sensitivity.',
              hash_main=sha(main),hash_fresh=sha(fresh),hash_roster=sha(fresh.with_name('roster.json')),
              sources={k:sha(base/'code'/k) for k in ('direct_fixed.py','native_time.py','paths.py','fresh_native.py')},
              original_native=sha(base/'actor/native.py'))
    path=root/'protocol.json'
    if path.exists():assert load(path)==spec
    else:
        assert not list((root/'native').rglob('*.npz'))
        atomic_json(path,spec)
    for seed in spec['seeds']:
        name=f'physical_direct_{seed}';pt=base/'models'/(name+'.pt');training=base/'locks'/(name+'.json')
        lock=dict(seed=seed,mode=spec['mode'],weight=sha(pt),training_receipt=sha(training),protocol=sha(path))
        assert lock['weight']==load(training)['weight']
        target=root/'locks'/f'{name}.json'
        if target.exists():assert load(target)==lock
        else:atomic_json(target,lock)
    stamp=root/'registered.json'
    if not stamp.exists():
        assert not list((root/'native').rglob('*.npz'))
        atomic_json(stamp,dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),native_rows_at_registration=0,protocol=sha(path)))

@torch.inference_mode()
def execute(base,lane):
    from sim_client import Sim
    torch.set_num_threads(2)
    root=base/'direct_fixed';path=root/'protocol.json';spec=load(path)
    assert load(root/'registered.json')['protocol']==sha(path)
    assert all(sha(base/'code'/k)==v for k,v in spec['sources'].items())
    width=8;camera=Camera(base/'inputs',Path(os.environ['INERTIA_V1C']));pool=ThreadPoolExecutor(width)
    env=list(pool.map(lambda j:Sim(port=26000+12*lane+j,server=str(base/'inputs/server.py'),log=str(root/'logs'/f'sim_{lane}_{j}.log')),range(width)))
    try:
        for cohort,cases in spec['cases'].items():
            for seed in spec['seeds']:
                name=f'physical_direct_{seed}';tag=name+'_fixed';lock=root/'locks'/(name+'.json');metadata=load(lock);pt=base/'models'/(name+'.pt')
                assert sha(pt)==metadata['weight'] and metadata['protocol']==sha(path)
                ck=torch.load(pt,map_location='cpu',weights_only=True)
                actor=PhysicalActor('physical_direct').cuda().eval();actor.load_state_dict(ck['state'])
                folder=root/'native'/cohort/tag;folder.mkdir(exist_ok=True)
                jobs=[(c,folder/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}.npz") for c in cases[lane::2]]
                jobs=[v for v in jobs if not v[1].exists()]
                for start in range(0,len(jobs),width):
                    batch=jobs[start:start+width]
                    obs=list(pool.map(lambda item:item[0].fresh_reset(item[1]['suite'],item[1]['task'],item[1]['init']),zip(env,[r[0] for r in batch])))
                    sessions={}
                    for j,((case,_),o) in enumerate(zip(batch,obs)):
                        gate=partial(TimedControl,case=case,rule='fixed',source_duration=ck['selected']['duration_weights'])
                        sessions[j]=observe_trial(env[j],camera,actor,base,tag,case,o,sha(lock),controller=gate,weight_hash=metadata['weight'])
                    images={j:next(g) for j,g in sessions.items()}
                    while images:
                        ids=list(images);features=camera.encode([images[j] for j in ids])
                        applied=[sessions[j].send(z) for j,z in zip(ids,features)]
                        observations=list(pool.map(lambda item:env[item[0]].step(item[1]),zip(ids,applied)))
                        for j,o in zip(ids,observations):
                            try:images[j]=sessions[j].send(o)
                            except StopIteration as result:
                                v=result.value;n=v['steps'];cut=np.asarray(v['launch'])
                                assert np.array_equal(cut,np.arange(0,n,6))
                                assert np.array_equal(v['a'],np.asarray(v['proposal'])[np.arange(n)//6,np.arange(n)%6])
                                v.pop('z');v.pop('memory');store(batch[j][1],v);del images[j]
                    print(cohort,seed,lane,start+len(batch),len(jobs),flush=True)
    finally:
        list(pool.map(lambda e:e.close(),env));pool.shutdown()
    (root/f'lane_{lane}.complete').touch()

if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='register':register(base)
    else:execute(base,int(sys.argv[2]))
