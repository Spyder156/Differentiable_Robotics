"""Use one real camera/motor request until two trained visual clocks physically branch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch
from native_anchor import AnchorAssets
from pixel_clock_model import Scheduler,load_heads
from sim_client import Sim


def observation_hash(obs):
    return sha256(obs['img'].tobytes()+obs['wrist'].tobytes()+obs['state'].tobytes()).hexdigest()


def camera_difference(a,b):
    d=np.abs(a.astype(np.int16)-b)
    return int(np.count_nonzero(d.any(-1))),int(d.max())


def motor(conn,row,ordinal,obs):
    uid=f"fclock/{row['task']}/{row['init']}/{ordinal}".encode()
    seed=int.from_bytes(sha256(uid).digest()[:8],'little')
    conn.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'],seed=seed))
    plan=np.asarray(conn.recv())
    if plan.shape!=(10,7) or not np.isfinite(plan).all():raise ValueError('Invalid complete motor plan')
    if ordinal==0 and sha256(plan.tobytes()).hexdigest()!=row['first_plan']:
        raise ValueError('Initial proposal differs from the physical original')
    return plan,seed


def write_npz(path,**arrays):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)


def pair(row,sims,pool,assets,bank,conn,out):
    modes=row['modes']
    obs=list(pool.map(lambda sim:sim.fresh_reset(row['suite'],row['task'],row['init']),sims))
    initial=list(pool.map(lambda sim:sim.fingerprint(),sims))
    if any(x!=row['reset'] for x in initial) or any(observation_hash(v)!=row['observation'] for v in obs):
        raise ValueError('Native physical reset or camera/proprio control differs')
    arms=[];requests=[]
    for mode in modes:
        arms.append(dict(clock=Scheduler(mode,bank.get(mode,[])),surface=assets.state(assets.task_id(obs[0]['task'])),
            prev=np.zeros(7,np.float32),actions=[],q=[],cuts=[],plans=[],score=[],rgb=[],wrist=[],frame_times=[],success=False))
    active=[0,1];fork=None;fork_digest=None;world_differences=[];horizon=obs[0]['max_steps']
    for t in range(horizon):
        if not active:break
        shared=fork is None
        if shared:
            if len(active)!=2 or not np.array_equal(obs[0]['state'],obs[1]['state']):raise ValueError('Physical states differ before clock choice')
            front=camera_difference(obs[0]['img'],obs[1]['img']);wrist=camera_difference(obs[0]['wrist'],obs[1]['wrist'])
        views={j:(obs[0] if shared else obs[j]) for j in active}
        cuts={}
        for j in active:
            v=views[j];a=arms[j];c=a['clock']
            if t%12==0:
                a['rgb'].append(v['img'][::2,::2].copy());a['wrist'].append(v['wrist'][::2,::2].copy());a['frame_times'].append(t)
            z=a['surface'].observe(assets.vision_batch([v['img']])[0]) if c.needs_scene else torch.zeros(256,device='cuda')
            c.observe_image(v['img'])
            cuts[j],score=c.tick(t,z,v['state'],a['prev']);a['score'].append(score)
        if shared and (front[0] or wrist[0]):
            world_differences.append(dict(t=t,front_pixels=front[0],front_max=front[1],wrist_pixels=wrist[0],
                                          wrist_max=wrist[1],actual_query=bool(any(cuts.values()))))
        shared_call=shared and cuts[0] and cuts[1]
        if shared and cuts[0]!=cuts[1]:
            digests=list(pool.map(lambda s:s.fingerprint(),sims))
            if digests[0]!=digests[1]:raise ValueError('State fingerprint differs at the actual choice')
            fork=t;fork_digest=digests[0]
        commands=[]
        for j in active:
            a=arms[j];v=views[j]
            if cuts[j]:
                if shared_call and j==1:
                    plan=arms[0]['plans'][-1].copy()
                else:
                    plan,seed=motor(conn,row,len(a['cuts']),v)
                    if shared_call:
                        requests.append(dict(t=t,seed=seed,img=v['img'].copy(),wrist=v['wrist'].copy(),q=v['state'].copy(),plan=plan.copy()))
                a['plans'].append(plan);a['cuts'].append(t)
            age=t-a['cuts'][-1]
            if age not in range(10):raise ValueError('Exhausted original motor plan')
            cmd=a['plans'][-1][age].copy();a['actions'].append(cmd);a['q'].append(v['state'].copy());a['prev']=cmd;commands.append(cmd)
        if fork is None and not np.array_equal(commands[0],commands[1]):raise ValueError('Shared input produced different commands')
        replies=list(pool.map(lambda x:sims[x[0]].step(x[1]),zip(active,commands)))
        pending=[]
        for j,res in zip(active,replies):
            a=arms[j];obs[j].update(res);a['success']=bool(res['success'])
            if not res['done'] and t+1<horizon:pending.append(j)
            else:
                a['rgb'].append(res['img'][::2,::2].copy());a['wrist'].append(res['wrist'][::2,::2].copy());a['frame_times'].append(t+1)
        active=pending
    summary=dict(row=row,fork=fork,fork_digest=fork_digest,raw_world_camera_differences=world_differences,
                 common_query_count=len(requests),common_query_times=[r['t'] for r in requests],arms={})
    for mode,a in zip(modes,arms):
        n=len(a['actions']);starts=np.asarray(a['cuts'])
        for t in range(0,n-15,16):
            phases=starts[(starts>=t)&(starts<t+16)]-t
            if len(phases)!=2 or phases[0]!=0 or phases[1] not in range(6,11):raise ValueError('Planning quota mismatch')
        write_npz(out/(row['key']+'__'+mode+'.npz'),action=a['actions'],q=a['q'],cuts=starts,plans=a['plans'],
                  scores=a['score'],rgb=a['rgb'],wrist=a['wrist'],frame_times=a['frame_times'],steps=n,success=a['success'])
        summary['arms'][mode]=dict(success=a['success'],steps=n,calls=len(starts))
    if fork is None and list(summary['arms'].values())[0]!=list(summary['arms'].values())[1]:
        raise ValueError('Indistinguishable controller decisions have inconsistent terminal results')
    write_npz(out/(row['key']+'__common.npz'),times=[r['t'] for r in requests],seeds=np.uint64([r['seed'] for r in requests]),
              rgb=[r['img'] for r in requests],wrist=[r['wrist'] for r in requests],q=[r['q'] for r in requests],plans=[r['plan'] for r in requests])
    tmp=out/(row['key']+'.part');tmp.write_text(json.dumps(summary,indent=2));tmp.replace(out/(row['key']+'.json'))
    print(row['key'],fork,summary['arms'],flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('study',type=Path)
    p.add_argument('official',type=Path);p.add_argument('socket');p.add_argument('--port',type=int,default=17974)
    a=p.parse_args();selection=json.loads((a.out/'selection.json').read_text());protocol=json.loads((a.out/'protocol.json').read_text())
    if sha256((a.study/'protocol.json').read_bytes()).hexdigest()!=protocol['parent'] or sha256((a.study/'models/L8/native_lock.json').read_bytes()).hexdigest()!=protocol['weights']:
        raise ValueError('Pixel parent or trained model lock changed')
    bank=load_heads(a.study);assets=AnchorAssets();out=a.out/'native';out.mkdir(exist_ok=True)
    with ExitStack() as st:
        sims=[]
        for j in range(2):
            sim=Sim(port=a.port+j,server=str(a.official/'code/sim_server.py'),log=str(a.out/'logs'/f'engine{j}.log'))
            sims.append(sim);st.callback(sim.close)
        pool=st.enter_context(ThreadPoolExecutor(2))
        conn=st.enter_context(Client(a.socket,family='AF_UNIX'))
        for row in selection['rows']:
            if not (out/(row['key']+'.json')).exists():pair(row,sims,pool,assets,bank,conn,out)
        conn.send(None)


if __name__=='__main__':main()
