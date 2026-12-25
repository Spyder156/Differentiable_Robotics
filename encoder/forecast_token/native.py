"""Matched native evaluation of horizon-conditioned tokens. All arms for a given start run on one GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from native_anchor import AnchorAssets
from sim_client import Sim


CONFIGS = {
    'geometry':('geometry','learned','matched'),
    'free':('free','learned','matched'),
    'fixed':('fixed','learned','matched'),
    'alternate_matched':('geometry','alternating','matched'),
    'alternate_ten':('geometry','alternating','ten')
}


def trials():
    # One independent task-stratified wave for seed 11; expanded waves reuse tasks with new starts.
    for seed,init in ((11,30),(22,30),(33,30),(11,31),(22,31),(33,31)):
        for task in (0,2,4,6,8):
            for suite in ('spatial','object','goal','10'):
                yield seed,suite,task,init


def save(p,**data):
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as handle:np.savez_compressed(handle,**data)
    tmp.replace(p)


@torch.inference_mode()
def evaluate(root,devices,port):
    assets=AnchorAssets();models=root/'models';out=root/'native';out.mkdir(parents=True,exist_ok=True)
    # AnchorAssets configures the historical language model before its first import.
    from model import ForecastController
    selection=[tuple(t) for t in trials()]
    templates={}
    active_seed=None
    lock=root/'native_lock.json'
    spec=dict(configs=CONFIGS,trials=selection,enc_sha256=hashlib.sha256((root/'code/native_anchor.py').read_bytes()).hexdigest(),
              sources={s:hashlib.sha256((root/'code'/s).read_bytes()).hexdigest() for s in ('model.py','native.py','forecast_fit.py','sim_server.py','sim_client.py')},
              weights={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(models.glob('*.pt'))})
    if len(spec['weights'])!=9:raise ValueError('All nine models must be frozen before native evaluation')
    if lock.exists():
        if lock.read_text()!=json.dumps(spec,sort_keys=True):raise RuntimeError('Locked forecast benchmark changed')
    else:lock.write_text(json.dumps(spec,sort_keys=True))
    if devices!=len(CONFIGS):raise ValueError('Each forecast arm requires a dedicated simulation engine')
    sims=[]
    try:
        for i in range(devices):
            sims.append(Sim(port=port+i,server=str(root/'code/sim_server.py'),log=str(root/f'logs/engine{port+i}.log')))
        with ThreadPoolExecutor(max_workers=devices) as pool:
            for seed,suite,tid,init in selection:
                if seed!=active_seed:
                    templates.clear()
                    active_seed=seed
                uid=f'{seed}_{suite}_{tid}_{init}'
                remaining=[k for k in CONFIGS if not (out/(uid+'_'+k+'.npz')).exists()]
                if remaining and len(remaining)!=devices:remaining=list(CONFIGS)
                for off in range(0,len(remaining),devices):
                    names=remaining[off:off+devices]
                    obs=list(pool.map(lambda s:s.fresh_reset(suite,tid,init),sims[:len(names)]))
                    digests=list(pool.map(lambda s:s.fingerprint(),sims))
                    if len(set(digests))!=1:raise ValueError(f'Native start mismatch BEFORE {uid}: {digests}')
                    actors=[];policies=[];histories=[]
                    for name,r in zip(names,obs):
                        actors.append(assets.state(assets.task_id(r['task'])))
                        mode,schedule,content=CONFIGS[name]
                        if mode not in templates:
                            templates[mode]=ForecastController(models/f'{mode}_{seed}.pt')
                        p=templates[mode].fork()
                        p.schedule=schedule
                        p.content=content
                        p.reset(assets.task_id(r['task']));policies.append(p)
                        histories.append(dict(cuts=[],commands=[],images=[r['img'][::2,::2].copy()],q=[],previous=np.zeros(7,np.float32),
                                              initial=hashlib.sha256(r['img'].tobytes()+r['state'].tobytes()).hexdigest()))
                    active=list(range(len(names)))
                    for t in range(obs[0]['max_steps']):
                        applied=[]
                        for j in active:
                            r=obs[j];hist=histories[j]
                            z=actors[j].observe(assets.vision_batch([r['img']])[0])
                            a,info=policies[j].step(z,r['state'],hist['previous'])
                            if info['start']:hist['cuts'].append(t)
                            if t and t%12==0:hist['images'].append(r['img'][::2,::2].copy())
                            cmd=assets.native_action(a);applied.append(cmd)
                            hist['commands'].append(cmd);hist['q'].append(r['state']);hist['previous']=cmd
                        nxt=list(pool.map(lambda args:sims[args[0]].step(args[1]),zip(active,applied)))
                        pending=[]
                        for j,r in zip(active,nxt):
                            obs[j].update(r)
                            if not r['done'] and t+1<obs[j]['max_steps']:
                                pending.append(j);continue
                            h=histories[j];cuts=np.array(h['cuts']);steps=len(h['commands'])
                            for block in range(steps//20):
                                if np.count_nonzero((cuts>=20*block)&(cuts<20*(block+1)))!=2:
                                    raise ValueError('Planning quota violated')
                            save(out/(uid+'_'+names[j]+'.npz'),seed=seed,suite=suite,task=tid,init=init,name=names[j],
                                 success=bool(r['success']),steps=steps,cuts=cuts,q=np.stack(h['q']),action=np.stack(h['commands']),
                                 rgb=np.stack(h['images']+[r['img'][::2,::2].copy()]),start_hash=h['initial'],sim_digest=digests[j])
                        active=pending
                        if not active:break
                    print(uid,names,flush=True)
    finally:
        for sim in sims:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--port',type=int,default=17340);p.add_argument('--engines',type=int,default=5)
    a=p.parse_args();evaluate(a.root,a.engines,a.port)
