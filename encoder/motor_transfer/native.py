"""Run one shared target-trained motor controller with source-frozen or analytical clocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from motor import Motor
from native_anchor import AnchorAssets
from sim_client import Sim


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,**values):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**values)
    tmp.replace(path)


@torch.inference_mode()
def evaluate(root,primary,port,server):
    assets=AnchorAssets()
    # The original architecture reads language settings on first import.
    from analytic_clock import GripperClock
    from multichunk import DestinationController
    gate_paths={m:primary/'models'/f'{m}_s11.pt' for m in ('geometry','free')}
    gates={m:DestinationController(p,schedule='quota40') for m,p in gate_paths.items()}
    motor_file=root/'models/motor.pt'
    if sha(motor_file)!=json.loads((root/'models/lock.json').read_text())['sha256']:
        raise ValueError('Unsealed motor weights')
    net=Motor().cuda().eval()
    net.load_state_dict(torch.load(motor_file,map_location='cuda',weights_only=True)['weights'])
    methods=('geometry','free','fixed10','gripper')
    cases=[(start,task,['fixed10'] if start==19 else methods) for start in (19,27,35,46) for task in range(10)]
    spec=dict(cases=cases,gate_weights={m:sha(p) for m,p in gate_paths.items()},motor=sha(motor_file),
              source=sha(Path(__file__)),geometry_source=sha(primary/'code/multichunk.py'),
              gripper_source=sha(primary/'code/analytic_clock.py'),split=sha(root/'models/split.json'))
    lock=root/'native_lock.json';encoded=json.dumps(spec,sort_keys=True)
    if lock.exists() and lock.read_text()!=encoded:raise ValueError('Transfer study lock differs')
    lock.write_text(encoded)
    sims=[]
    try:
        for p in range(port,port+4):
            sims.append(Sim(port=p,server=str(server),log=str(root/'logs'/f'engine{p}.log')))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start,tid,planned in cases:
                uid=f't{tid:02d}_i{start:02d}'
                modes=[m for m in planned if not (root/'results'/f'{uid}_{m}.npz').exists()]
                if not modes:continue
                obs=list(pool.map(lambda s:s.reset('10',tid,start),sims[:len(modes)]))
                agents=[]
                for name,r in zip(modes,obs):
                    task=assets.task_id(r['task'])
                    if not 0<=task<10:raise ValueError('Incorrect motor task')
                    gate=gates[name].fork() if name in gates else None
                    if gate:gate.reset(task)
                    initial=hashlib.sha256(r['img'].tobytes()+r['state'].tobytes()).hexdigest()
                    agents.append(dict(task=torch.tensor([task],device='cuda'),vision=assets.state(task),gate=gate,
                        clock=GripperClock(),initial=initial,z=[],q=[],previous=[],commands=[],cuts=[],scores=[],
                        images=[r['img'][::2,::2].copy()],first_z=None,plan=None,opened=0))
                active=list(range(len(modes)))
                for t in range(obs[0]['max_steps']):
                    cmds=[]
                    for j in active:
                        h=agents[j];r=obs[j];mode=modes[j]
                        z=h['vision'].observe(assets.vision_batch([r['img']])[0]).reshape(256)
                        if t==0:h['first_z']=z.cpu().numpy()
                        prev=h['commands'][-1] if t else np.zeros(7,np.float32)
                        if h['gate'] is not None:
                            _,detail=h['gate'].step(z,r['state'],prev)
                            cut=detail['start'];score=detail['score']
                        elif mode=='fixed10':cut=t%10==0;score=0.
                        else:cut=bool(h['clock'].tick([prev[6]])[0]);score=0.
                        q=torch.as_tensor(r['state'],device='cuda',dtype=torch.float32)
                        a=torch.as_tensor(prev,device='cuda',dtype=torch.float32)
                        h['z'].append(z);h['q'].append(q);h['previous'].append(a);h['scores'].append(score)
                        if cut:
                            h['cuts'].append(t);h['opened']=t
                            inputs=[]
                            for field in ('z','q','previous'):
                                recent=h[field][-6:];inputs.append(torch.stack([recent[0]]*(6-len(recent))+recent)[None])
                            h['plan']=net.predict(*inputs,h['task'])
                        age=t-h['opened']
                        if not 0<=age<20:raise ValueError('Clock exceeded motor token support')
                        pred=net.decode(h['plan'],z[None],q[None],a[None],h['task'],torch.tensor([age],device='cuda'))
                        cmd=net.native(pred)[0].cpu().numpy()
                        cmds.append(cmd);h['commands'].append(cmd)
                        if t and t%16==0:h['images'].append(r['img'][::2,::2].copy())
                    replies=list(pool.map(lambda x:sims[x[0]].step(x[1]),zip(active,cmds)))
                    pending=[]
                    for j,reply in zip(active,replies):
                        obs[j].update(reply)
                        if not reply['done'] and t+1<obs[j]['max_steps']:
                            pending.append(j);continue
                        h=agents[j]
                        save(root/'results'/f'{uid}_{modes[j]}.npz',task=tid,init=start,mode=modes[j],task_id=int(h['task'].item()),
                            success=bool(reply['success']),steps=t+1,actions=np.stack(h['commands']),cuts=h['cuts'],
                            start_digest=h['initial'],first_z=h['first_z'],q=torch.stack(h['q']).cpu().numpy(),
                            rgb=np.stack(h['images']+[reply['img'][::2,::2].copy()]),scores=h['scores'])
                    active=pending
                    if not active:break
                print(uid,modes,flush=True)
    finally:
        for s in sims:s.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('primary',type=Path)
    p.add_argument('--port',type=int,default=17440);p.add_argument('--server',type=Path,default=Path('/workspace/sim/sim_server.py'))
    a=p.parse_args()
    for d in ('logs','results'):(a.root/d).mkdir(exist_ok=True)
    evaluate(a.root,a.primary,a.port,a.server)
