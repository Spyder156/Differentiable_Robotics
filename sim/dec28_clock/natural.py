"""Run matched real LIBERO trials for generative geometry, fixed, and source timings."""
import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import time
import numpy as np
from sim_client import Sim


def seed_at(case,ordinal,stream='motor'):
    key=f"{stream}/{case['suite']}/{case['task']}/{case['init']}/{ordinal}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')


def case_name(case):
    return f"{case['suite']}_t{case['task']:02}_i{case['init']:02}"


def digest(obs):
    return hashlib.sha256(obs['img'].tobytes()+obs['wrist'].tobytes()+obs['state'].tobytes()).hexdigest()


def infer(conn,obs,seed):
    conn.send({k:obs[k] for k in ('img','wrist','state','task')}|{'seed':seed})
    result=conn.recv()
    if result['plan'].shape!=(10,7) or not np.isfinite(result['plan']).all() or result['k'] not in range(1,11):
        raise ValueError('Invalid policy output')
    return result


def interval(mode,call,t,case,outcome,cal):
    if mode=='geo':return outcome['k']
    if mode in ('fixed2','fixed8','fixed10'):return int(mode[5:])
    if mode=='budget_geo':
        if t%16==0:return int(np.clip(outcome['k'],6,10))
        return 16-t%16
    if mode=='cadence':
        mean=np.mean(cal)
        return int(np.rint(mean*(call+1))-np.rint(mean*call))
    if mode=='draw':return int(cal[seed_at(case,call,'independent-horizon')%len(cal)])
    raise KeyError(mode)


def execute(path,case,mode,sim,conn,cal):
    if path.exists():return
    obs=sim.fresh_reset(case['suite'],case['task'],case['init'])
    sig=sim.fingerprint();camera=digest(obs);name=obs['task']
    cuts=[];ks=[];choices=[];motions=[];profs=[];plans=[];images=[];wrists=[];steps=[];robot=[];commands=[];cost=[]
    total=0.;next_call=0
    for t in range(obs['max_steps']):
        if t%10==0:
            images.append(obs['img'][::2,::2]);wrists.append(obs['wrist'][::2,::2]);steps.append(t)
        if t==next_call:
            before=time.perf_counter();result=infer(conn,obs,seed_at(case,len(cuts)));cost.append(time.perf_counter()-before)
            span=interval(mode,len(cuts),t,case,result,cal)
            if not 1<=span<=10:raise ValueError('Execution outside motor bounds')
            next_call=t+span
            cuts.append(t);ks.append(result['k']);choices.append(span);motions.append(result['motion']);profs.append(result['profile']);plans.append(result['plan'])
        action=plans[-1][t-cuts[-1]].copy()
        commands.append(action);robot.append(obs['state'])
        start=time.perf_counter();obs.update(sim.step(action));total+=time.perf_counter()-start
        if obs['done']:break
    n=len(commands);images.append(obs['img'][::2,::2]);wrists.append(obs['wrist'][::2,::2]);steps.append(n)
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**case,mode=mode,instruction=name,success=bool(obs['success']),steps=n,
          digest=sig,camera=camera,cuts=cuts,requested=ks,chosen=choices,motion=motions,profiles=profs,plan=plans,
          action=commands,state=robot,rgb=images,wrist=wrists,frame_times=steps,query_sec=cost,sim_sec=total)
    tmp.replace(path)
    print(path.stem,int(obs['success']),n,len(cuts),flush=True)


def run(root,socket,server):
    spec=json.loads((root/'protocol.json').read_text())
    server=Sim(port=21604,server=str(server),log=str(root/'sim.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for phase in ['calibration','natural']:
                folder=root/phase;folder.mkdir(exist_ok=True);cal=[]
                if phase=='natural':
                    for p in sorted((root/'calibration').glob('*.npz')):
                        with np.load(p) as f:cal.extend(f['requested'].tolist())
                    if len(cal)<30:raise ValueError('Insufficient source calibration')
                    (root/'calibration.json').write_text(json.dumps(dict(n=len(cal),mean=np.mean(cal),hist=np.bincount(cal,minlength=11).tolist())))
                for case in spec[phase]:
                    for mode in (['geo'] if phase=='calibration' else spec['modes']):
                        execute(folder/(case_name(case)+'_'+mode+'.npz'),case,mode,server,conn,cal)
            conn.send(None)
    finally:server.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('socket');p.add_argument('server',type=Path)
    arg=p.parse_args();run(arg.root,arg.socket,arg.server)
