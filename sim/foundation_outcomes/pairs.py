"""Run both consequences of moving one interior query in a capable frozen pi0.5 controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch

from native_anchor import AnchorAssets
from sim_client import Sim


def seed(*parts):
    return int.from_bytes(hashlib.sha256('/'.join(map(str,parts)).encode()).digest()[:8],'little')


def design():
    result=[]
    specs=[('train',range(6),(3,9,18,24,29,38)),('calibration',(6,7),(4,20,40)),
           ('gate_heldout',(8,9),(7,22,33,47)),('motor_known_long',range(10),(7,22,33,47))]
    for split,tasks,starts in specs:
        suites=('10',) if split=='motor_known_long' else ('spatial','object','goal')
        for start in starts:
            for task in tasks:
                for suite in suites:
                    key=f'{suite}_t{task:02d}_i{start:02d}'
                    base=(1+seed('interior',key)%6)*16
                    result.append(dict(split=split,suite=suite,task=task,init=start,base=base,key=key))
    return result


def receipt(root,official):
    p=root/'protocol.json'
    code=Path(__file__).parent
    spec=dict(pairs=design(),utility='terminal success + 0.20*(1 - native steps / official horizon)',
              modes=['geometry','free','fixed8'],
              native_panel=[dict(suite='10',task=t,init=i) for i in (15,32) for t in range(10)],
              measured='Two actual native futures; same query counts in each complete block, noise by common query ordinal.',
              official=hashlib.sha256((official/'protocol.json').read_bytes()).hexdigest(),
              source={n:hashlib.sha256((code/n).read_bytes()).hexdigest() for n in ('pairs.py','branch_fit.py','deploy.py','README.md')})
    encoded=json.dumps(spec,sort_keys=True)
    if p.exists() and p.read_text()!=encoded:raise ValueError('Foundation outcome protocol changed')
    p.write_text(encoded)
    return spec


@torch.inference_mode()
def run(root,official,stage,socket,port):
    spec=receipt(root,official)
    if stage=='seal':return
    if stage=='test' and not (root/'heads/lock.json').is_file():raise ValueError('Outcome heads must be frozen first')
    take={'train','calibration'} if stage=='source' else {'gate_heldout','motor_known_long'}
    out=root/'pairs';out.mkdir(exist_ok=True);assets=AnchorAssets()
    sims=[]
    try:
        for j in range(2):
            sims.append(Sim(port=port+j,server=str(official/'code/sim_server.py'),log=str(root/'logs'/f'engine{j}.log')))
        with Client(socket,family='AF_UNIX') as conn, ThreadPoolExecutor(max_workers=2) as pool:
            for r in spec['pairs']:
                if r['split'] not in take:continue
                p=out/(r['key']+'.npz')
                if p.exists():continue
                obs=list(pool.map(lambda s:s.fresh_reset(r['suite'],r['task'],r['init']),sims))
                sig=list(pool.map(lambda s:s.fingerprint(),sims))
                if len(set(sig))!=1:raise ValueError('Physical fingerprint differs at reset')
                visual=assets.state(assets.task_id(obs[0]['task']))
                history=[];before=[];end_images=[None,None];arm=[];fork=r['base']+6
                unused_wrist_differences=[]
                for _ in range(2):arm.append(dict(actions=[],cuts=[],plans=[],step=0,won=False,previous=np.zeros(7,np.float32),next=0))
                active=[0,1];fork_digest='';horizon=obs[0]['max_steps']
                for t in range(horizon):
                    if not active:break
                    common=t<=fork
                    if common:
                        if len(active)!=2 or any(not np.array_equal(obs[0][k],obs[1][k]) for k in ('state','img')):
                            raise ValueError(f'Physical or external-camera histories differ before decision {r["key"]} {t}')
                        if not np.array_equal(obs[0]['wrist'],obs[1]['wrist']):
                            # The frozen motor sees the wrist at queries. The per-tick mixer sees the external image.
                            if t==fork or any(t==arm[j]['next'] for j in active):
                                raise ValueError(f'Wrist input differs at an observed query or fork {r["key"]} {t}')
                            pixels=np.abs(obs[0]['wrist'].astype(np.int16)-obs[1]['wrist'].astype(np.int16))
                            unused_wrist_differences.append((t,int(np.any(pixels,axis=-1).sum()),int(pixels.max())))
                        z=visual.observe(assets.vision_batch([obs[0]['img']])[0])
                        history.append(np.r_[z.cpu().numpy(),obs[0]['state'],arm[0]['previous']].astype(np.float32));history=history[-16:]
                        if t in (fork-8,fork-4,fork):before.append(obs[0]['img'][::2,::2].copy())
                        if t==fork:
                            d=list(pool.map(lambda s:s.fingerprint(),sims))
                            if len(set(d))!=1:raise ValueError('Simulators differ before the actual fork')
                            fork_digest=d[0]
                    commands=[]
                    for j in active:
                        a=arm[j]
                        if t==a['next']:
                            # The base launch at the start of the intervention block is shared.
                            ordinal=len(a['cuts'])
                            if j==1 and t<fork:
                                plan=arm[0]['plans'][-1].copy()
                            else:
                                conn.send(dict(img=obs[j]['img'],wrist=obs[j]['wrist'],state=obs[j]['state'],
                                               task=obs[j]['task'],seed=seed('outcome-clock',r['key'],ordinal)))
                                plan=conn.recv()
                            if plan.shape!=(10,7) or not np.isfinite(plan).all():raise ValueError('Invalid motor output')
                            a['cuts'].append(t);a['plans'].append(plan)
                            if t==r['base']:length=6 if j==0 else 10
                            elif t==r['base']+(6 if j==0 else 10):length=10 if j==0 else 6
                            else:length=8
                            a['next']=t+length
                        cmd=a['plans'][-1][t-a['cuts'][-1]].copy();commands.append(cmd);a['actions'].append(cmd);a['previous']=cmd
                    if t<fork and not np.array_equal(commands[0],commands[1]):raise ValueError('Unequal controls before decision')
                    replies=list(pool.map(lambda y:sims[y[0]].step(y[1]),zip(active,commands)))
                    pending=[]
                    for j,response in zip(active,replies):
                        obs[j].update(response);a=arm[j];a['step']=t+1;a['won']=bool(response['success'])
                        if not response['done'] and t+1<horizon:pending.append(j)
                        else:end_images[j]=response['img'][::2,::2].copy()
                    active=pending
                steps=np.array([a['step'] for a in arm]);won=np.array([a['won'] for a in arm])
                if not fork_digest and (steps[0]!=steps[1] or won[0]!=won[1]):raise ValueError('Pre-fork outcomes disagree')
                info=dict(**r,obs=np.stack(history),before=np.asarray(before),terminal=np.stack(end_images),success=won,steps=steps,horizon=horizon,
                         digest=fork_digest,reset=sig[0],utility=won.astype(float)+.2*(1-steps/horizon),
                         unused_wrist_differences=np.asarray(unused_wrist_differences,dtype=np.int32).reshape(-1,3))
                for j,a in enumerate(arm):
                    cuts=np.array(a['cuts'])
                    for k in range(a['step']//16):
                        if np.count_nonzero((cuts>=k*16)&(cuts<(k+1)*16))!=2:raise ValueError('Call budget differs')
                    info['cuts'+str(j)]=cuts;info['action'+str(j)]=np.stack(a['actions'])
                tmp=p.with_suffix('.part')
                with tmp.open('wb') as f:np.savez_compressed(f,**info)
                tmp.replace(p);print(r['key'],flush=True)
            conn.send(None)
    finally:
        for sim in sims:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path)
    p.add_argument('stage',choices=['seal','source','test']);p.add_argument('socket',nargs='?',default='');p.add_argument('--port',type=int,default=17660)
    a=p.parse_args();run(a.root,a.official,a.stage,a.socket,a.port)
