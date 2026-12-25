"""Run a pair of frozen clocks with exactly shared camera and motor draws until they disagree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch
from native import Scheduler,load_heads
from native_anchor import AnchorAssets
from sim_client import Sim


def assets_for(root,group,protocol):
    assets=AnchorAssets()
    lang=root/(group+'.npz')
    if hashlib.sha256(lang.read_bytes()).hexdigest()!=protocol['language'][group]:raise ValueError('Language file changed')
    with np.load(lang) as z:
        start=len(assets.words)
        for i,s in enumerate(z['sentences']):
            name=assets._clean(str(s))
            if name in assets.task_ids:raise ValueError('Duplicate target instruction')
            assets.task_ids[name]=start+i
        assets.words=torch.cat([assets.words,torch.as_tensor(z['tokens'],device=assets.device,dtype=assets.words.dtype)])
        assets.wordmask=torch.cat([assets.wordmask,torch.as_tensor(z['mask'],device=assets.device,dtype=assets.wordmask.dtype)])
    return assets


def query(conn,obs,row,count):
    key=f'fclock/{row["task"]}/{row["init"]}/{count}'
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
    conn.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'],seed=seed))
    value=conn.recv()
    if value.shape!=(10,7) or not np.isfinite(value).all():raise ValueError('Invalid motor response')
    return value


def pair(row,sims,pool,assets,heads,conn):
    modes=['geometry',row['control']]
    obs=list(pool.map(lambda s:s.fresh_reset('90',row['task'],row['init']),sims))
    sig=list(pool.map(lambda s:s.fingerprint(),sims))
    cameras=[hashlib.sha256(v['img'].tobytes()+v['wrist'].tobytes()+v['state'].tobytes()).hexdigest() for v in obs]
    if len(set(sig))!=1 or len(set(cameras))!=1 or (sig[0],cameras[0])!=(row['reset'],row['observation']):
        raise ValueError('Physical reset differs from the registered original')
    arms=[]
    for mode in modes:
        arms.append(dict(clock=Scheduler(mode,heads.get(mode,[])),visual=assets.state(assets.task_id(obs[0]['task'])),
            cuts=[],plans=[],action=[],q=[],rgb=[],wrist=[],times=[],scores=[],prev=np.zeros(7,np.float32),won=False))
    active=[0,1];fork=None;wrist_diffs=[];front_diffs=[];fingerprint='';horizon=obs[0]['max_steps']
    for t in range(horizon):
        if not active:break
        if fork is None:
            if len(active)!=2 or not np.array_equal(obs[0]['state'],obs[1]['state']):
                raise ValueError('Different common physical state')
            if not np.array_equal(obs[0]['img'],obs[1]['img']):front_diffs.append(t)
            if not np.array_equal(obs[0]['wrist'],obs[1]['wrist']):wrist_diffs.append(t)
        views={j:(obs[0] if fork is None else obs[j]) for j in active}
        cut={}
        for j in active:
            v=views[j];a=arms[j]
            if t%12==0:
                a['rgb'].append(v['img'][::2,::2].copy());a['wrist'].append(v['wrist'][::2,::2].copy());a['times'].append(t)
            z=torch.zeros(256,device='cuda') if modes[j]=='fixed8' else a['visual'].observe(assets.vision_batch([v['img']])[0])
            cut[j],score=a['clock'].tick(t,z,v['state'],a['prev']);a['scores'].append(score)
        shared_query=fork is None and cut[0] and cut[1]
        if fork is None and cut[0]!=cut[1]:
            hashes=list(pool.map(lambda s:s.fingerprint(),sims))
            if len(set(hashes))!=1:raise ValueError('Nonidentical simulator fingerprint at actual fork')
            fork=t;fingerprint=hashes[0]
        commands=[]
        for j in active:
            a=arms[j];v=views[j]
            if cut[j]:
                plan=arms[0]['plans'][-1].copy() if j==1 and shared_query else query(conn,v,row,len(a['cuts']))
                if t==0 and hashlib.sha256(plan.tobytes()).hexdigest()!=row['first_plan']:raise ValueError('Initial proposal differs')
                a['plans'].append(plan);a['cuts'].append(t)
            cmd=a['plans'][-1][t-a['cuts'][-1]].copy()
            a['q'].append(v['state'].copy());a['action'].append(cmd);a['prev']=cmd;commands.append(cmd)
        if fork is None and not np.array_equal(*commands):raise ValueError('Common command differs')
        replies=list(pool.map(lambda item:sims[item[0]].step(item[1]),zip(active,commands)))
        pending=[]
        for j,r in zip(active,replies):
            obs[j].update(r);a=arms[j];a['won']=bool(r['success'])
            if not r['done'] and t+1<horizon:pending.append(j)
            else:
                a['rgb'].append(r['img'][::2,::2].copy());a['wrist'].append(r['wrist'][::2,::2].copy());a['times'].append(t+1)
        active=pending
    records={}
    for name,a in zip(modes,arms):
        n=len(a['action'])
        for b in range(0,n-15,16):
            block=[s-b for s in a['cuts'] if b<=s<b+16]
            if len(block)!=2 or block[0]!=0 or block[1] not in range(6,11):raise ValueError('Wrong planning budget')
        records[name]=dict(action=np.stack(a['action']),q=np.stack(a['q']),cuts=np.asarray(a['cuts']),plans=np.stack(a['plans']),
            rgb=np.stack(a['rgb']),wrist=np.stack(a['wrist']),frame_times=a['times'],success=a['won'],steps=n,
            scores=a['scores'],sim_digest=sig[0],camera_digest=cameras[0],mode=name,task=row['task'],init=row['init'])
    return records,dict(fork=fork,fork_digest=fingerprint,unused_wrist_differences=wrist_diffs,unused_external_differences=front_diffs)


@torch.inference_mode()
def run(root,official,socket):
    protocol=json.loads((root/'protocol.json').read_text())
    rows=json.loads((root/'selection.json').read_text())['rows']
    loaded=None;assets=None
    heads=load_heads(root);out=root/'native';out.mkdir(exist_ok=True)
    sims=[]
    try:
        for j in range(2):
            sims.append(Sim(port=17954+j,server=str(official/'code/sim_server.py'),log=str(root/'logs'/f'sim{j}.log')))
        with Client(socket,family='AF_UNIX') as conn,ThreadPoolExecutor(max_workers=2) as pool:
            for row in rows:
                stem=f'{row["worker"]}_t{row["task"]:02d}_i{row["init"]:02d}_{row["control"]}'
                receipt=out/(stem+'.json')
                if receipt.exists():continue
                if row['worker']!=loaded:
                    loaded=row['worker'];assets=assets_for(root,loaded,protocol)
                arms,summary=pair(row,sims,pool,assets,heads,conn)
                for name,arr in arms.items():
                    dest=out/(stem+'_'+name+'.npz');temp=dest.with_suffix('.part')
                    with temp.open('wb') as f:np.savez_compressed(f,**arr)
                    temp.replace(dest)
                summary.update(row=row,success={k:int(v['success']) for k,v in arms.items()},steps={k:v['steps'] for k,v in arms.items()})
                tmp=receipt.with_suffix('.part');tmp.write_text(json.dumps(summary,indent=2));tmp.replace(receipt)
                print(stem,summary['success'],flush=True)
            conn.send(None)
    finally:
        for sim in sims:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path);p.add_argument('socket')
    a=p.parse_args();run(a.root,a.official,a.socket)
