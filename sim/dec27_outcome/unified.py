"""Matched native deployment for dense and fixed-ten multimodal policy families."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json,sys,time
import numpy as np
import torch
study=Path('/dev/shm/dec27_repr');sys.path.insert(0,str(study))
from unified_runtime import UnifiedMotor
from native_anchor import AnchorAssets
from native_inertia import OnlineInertia
from sim_client import Sim
out=Path('/dev/shm/dec27_outcome/unified');out.mkdir(exist_ok=True)
modes=['two_stage_fixed','two_stage_dense','single_fixed','single_dense','inertia_transfer_h192','anchor']
weights={m:study/'unified/inertia'/(m+'_11.pt') if m!='inertia_transfer_h192' else study/'hidden_width'/(m+'_11.pt') for m in modes[:-1]}
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
@torch.inference_mode()
def main():
    cases=[(s,t,29)for t in [0,4] for s in ['spatial','object','goal','10']]
    lock=dict(cases=cases,modes=modes,weights={m:digest(p)for m,p in weights.items()},runtime={p:digest(study/p)for p in ['unified_runtime.py','unified_model.py','width.py','model.py','runtime.py','correct.py','fit.py','projections.npz']},runner=digest(__file__))
    target=out/'lock.json';data=json.dumps(lock,indent=2)
    if target.exists() and target.read_text()!=data:raise ValueError('Frozen inputs changed')
    target.write_text(data);assets=AnchorAssets();encoder=OnlineInertia()
    with ExitStack() as stack:
        sims=[Sim(port=17840+i,server=str(Path(__file__).with_name('sim_server.py')),log=str(out/f'sim{i}.log'))for i in range(4)]
        for sim in sims:stack.callback(sim.close)
        pool=stack.enter_context(ThreadPoolExecutor(4))
        for block in (cases[:4],cases[4:]):
            expected=None
            for mode in modes:
                obs=list(pool.map(lambda v:v[0].fresh_reset(*v[1]),zip(sims,block)))
                fingerprints=list(pool.map(lambda s:s.fingerprint(),sims))
                signatures=[sha256(o['img'].tobytes()+o['state'].tobytes()).hexdigest() for o in obs]
                if expected is None:expected=fingerprints,signatures
                if expected!=(fingerprints,signatures):raise RuntimeError('Numerically unpaired initialization')
                paths=[out/f'{s}_t{t:02}_i{n:02}_{mode}.npz'for s,t,n in block];states=[]
                for o in obs:
                    task=assets.task_id(o['task'])
                    if mode=='anchor':policy=assets.state(task)
                    else:
                        policy=UnifiedMotor(weights[mode],study/'projections.npz','/workspace/aktok/text_clip.npz');policy.reset(task)
                        want='dense' if 'dense' in mode else 'fixed'
                        if policy.clock!=want:raise ValueError(f'Clock {policy.clock}, expected {want}')
                    states.append(dict(policy=policy,previous=np.zeros(7,np.float32),q=[],action=[],rgb=[],frame_times=[],cuts=[]))
                active=[j for j,p in enumerate(paths)if not p.exists()];tick=0
                while active:
                    commands=[]
                    for j in active:
                        e=states[j];o=obs[j];po=e['policy']
                        if mode=='anchor':
                            po.observe(assets.vision_batch([o['img']])[0]);normalized,info=po.command(10);cmd=assets.native_action(normalized);opened=info['start']
                        else:
                            opened=('dense' not in mode and tick%10==0)
                            if not po.wider and po.clock=='fixed':assert opened==(po.age==0)
                            cmd=po.step(encoder(o['img']),o['state'],e['previous'])
                        if opened:e['cuts'].append(tick)
                        if tick%12==0:e['rgb'].append(o['img'][::2,::2].copy());e['frame_times'].append(tick)
                        cmd=np.asarray(cmd,dtype=np.float32)
                        assert cmd.shape==(7,) and np.isfinite(cmd).all()
                        e['action'].append(cmd);e['q'].append(o['state'].copy());e['previous']=cmd;commands.append(cmd)
                    result=list(pool.map(lambda pair:sims[pair[0]].step(pair[1]),zip(active,commands)));pending=[]
                    for j,row in zip(active,result):
                        e=states[j];obs[j].update(row)
                        if not row['done'] and tick+1<obs[j]['max_steps']:pending.append(j);continue
                        e['rgb'].append(row['img'][::2,::2].copy());e['frame_times'].append(tick+1)
                        payload={k:e[k]for k in ['action','q','rgb','frame_times','cuts']}
                        with paths[j].with_suffix('.part').open('wb') as f:np.savez_compressed(f,**payload,success=bool(row['success']),steps=tick+1,motor_outputs=tick+1,clock='dense' if 'dense' in mode else 'fixed',fingerprint=fingerprints[j],initial=signatures[j])
                        paths[j].with_suffix('.part').replace(paths[j]);print(paths[j].name,row['success'],flush=True)
                    active=pending;tick+=1
    (out/'complete').write_text(str(time.time()))
if __name__=='__main__':main()
