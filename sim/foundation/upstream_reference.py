"""Execute the public five-action replanning cadence on the 32 registered native scenes."""
import argparse
from datetime import datetime, timezone
import json
from multiprocessing.connection import Client
from pathlib import Path
import sys
import time

import numpy as np


def record(root, output):
    from protocol import filehash
    plan = json.loads((root/'protocol.json').read_text())
    files = [Path(__file__),root/'protocol.json',root/'code/openpi_worker.py',root/'code/native.py',
             root/'code/sim_server.py',root/'code/sim_client.py',root/'upstream/examples/libero/main.py']
    payload = dict(arms=['upstream_fixed5'],waves=plan['waves'],
                   source_sha256={str(p):filehash(p) for p in files},
                   intervention='Official upstream example cadence. Five genuine actions per motor query; one plan contains ten. Identical public weights, transforms, hardware and observation/noise pairing as the preceding registered panel.',
                   design='Secondary external reference specified after the first registered wave. Same fixed 32 task/start combinations. Strict reset fingerprint and entire first model plan must equal independently recorded fixed-eight results. Distinct planner budget.',
                   noise=plan['noise'], comparison='Native success, actual planner calls and steady wall latency. Pair descriptive outcomes per scene with all five existing arms; query budgets differ.')
    dest=output/'protocol.json'
    if dest.exists():
        prior=json.loads(dest.read_text());prior.pop('utc')
        if prior!=payload:raise ValueError('Previously registered upstream reference changed')
    else:
        dest.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**payload),indent=2))
    return plan


def execute(root,out,spec,which,sim,conn,lock):
    from native import atomic,reset_signature,seed_at
    name=f'{spec[0]}_t{spec[1]:02}_i{spec[2]:02}'
    reference=root/'native'/which/'fixed8'/name
    expected=json.loads(reference.with_suffix('.json').read_text())
    dest=out/'native'/which;dest.mkdir(parents=True,exist_ok=True)
    rowfile=dest/(name+'.json')
    if rowfile.exists():
        row=json.loads(rowfile.read_text())
        if row['lock_sha256']!=lock or not rowfile.with_suffix('.npz').is_file():raise ValueError('Incomplete reference row')
        return
    obs=sim.fresh_reset(*spec)
    fingerprint,images=reset_signature(sim,obs)
    if (fingerprint,images)!=(expected['initial_sim_sha256'],expected['initial_camera_proprio_sha256']):
        raise ValueError(f'Physical comparison start changed: {name}')
    horizon,task=obs['max_steps'],obs['task']
    command=[];state=[];starts=[];plans=[];seeds=[];latency=[];frames=[];wrist=[];frame_steps=[]
    def sample(t):
        frames.append(obs['img'][::2,::2]);wrist.append(obs['wrist'][::2,::2]);frame_steps.append(t)
    started=time.monotonic()
    for t in range(horizon):
        if t%8==0:sample(t)
        if t%5==0:
            seed=seed_at(spec,len(starts));starts.append(t);seeds.append(seed)
            tick=time.monotonic()
            conn.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=task,seed=seed))
            plan=conn.recv();latency.append(time.monotonic()-tick);plans.append(plan)
            if t==0:
                with np.load(reference.with_suffix('.npz')) as baseline:
                    if not np.array_equal(plan,baseline['plans'][0]):raise ValueError(f'First action proposals differ: {name}')
        act=plan[t%5];command.append(act);state.append(obs['state']);obs=sim.step(act)
        if obs['done']:break
    steps=len(command);sample(steps)
    if starts!=list(range(0,steps,5)):raise ValueError('Unexpected external cadence')
    with np.load(reference.with_suffix('.npz')) as baseline:
        common=min(5,len(baseline['action']),steps)
        if not np.array_equal(np.stack(command[:common]),baseline['action'][:common]):raise ValueError('Different shared control prefix')
    path=rowfile.with_suffix('.npz');tmp=path.with_suffix('.part')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,action=command,state=state,cut_steps=starts,plans=plans,noise_seeds=np.uint64(seeds),
                            latency_s=latency,rgb=frames,wrist=wrist,frame_steps=frame_steps,end_state=obs['state'])
    tmp.replace(path)
    result=dict(suite=spec[0],task=spec[1],init=spec[2],instruction=task,arm='upstream_fixed5',
                success=bool(obs['success']),steps=steps,horizon=horizon,calls=len(starts),cut_steps=starts,
                initial_sim_sha256=fingerprint,initial_camera_proprio_sha256=images,lock_sha256=lock,
                identical_first_plan=True,identical_first_controls=common,seconds=time.monotonic()-started,trace=path.name)
    atomic(rowfile,result)
    print('UPSTREAM5',name,int(result['success']),steps,len(starts),flush=True)


def summary(root,out,plan):
    from native import atomic
    allrows=[]; costs=[]; paired={arm:[] for arm in plan['conditions']}
    for i,wave in enumerate(plan['waves'],1):
        folder='wave'+str(i)
        for spec in wave:
            name=f'{spec[0]}_t{spec[1]:02}_i{spec[2]:02}'
            path=out/'native'/folder/(name+'.json')
            row=json.loads(path.read_text());allrows.append(row)
            with np.load(path.with_suffix('.npz')) as data:
                costs.extend(data['latency_s'][1:])
                for j,t in enumerate(row['cut_steps']):
                    stop=min(row['steps'],t+5)
                    if not np.array_equal(data['action'][t:stop],data['plans'][j,:stop-t]):
                        raise ValueError('Unverified native command prefix')
            for arm in paired:
                old=json.loads((root/'native'/folder/arm/(name+'.json')).read_text())
                paired[arm].append(int(row['success'])-int(old['success']))
    if len(allrows)!=32:raise ValueError('Reference panel is incomplete')
    def count(rows):
        return dict(n=len(rows),success=sum(r['success'] for r in rows),calls=sum(r['calls'] for r in rows),
                    steps=sum(r['steps'] for r in rows))
    overall=count(allrows)
    results=dict(overall=overall,steady_ms=dict(n=len(costs),median=float(np.median(costs)*1000),p90=float(np.quantile(costs,.9)*1000)),
                 long=count([r for r in allrows if r['suite']=='10']),familiar=count([r for r in allrows if r['suite']!='10']),
                 calls_per_100_steps=100*overall['calls']/overall['steps'],
                 wins_losses_vs={arm:[x.count(1),x.count(-1)] for arm,x in paired.items()},
                 rows=[{k:r[k] for k in ('suite','task','init','instruction','success','calls','steps')} for r in allrows])
    atomic(out/'metrics.json',results)
    print(results['overall'],results['steady_ms'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--socket')
    p.add_argument('--port',type=int,default=17700);p.add_argument('--seal',action='store_true')
    a=p.parse_args();root=a.root;out=root/'reference5';out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root/'code'))
    from protocol import filehash
    plan=record(root,out)
    if a.seal:return
    from sim_client import Sim
    sim=Sim(port=a.port,server=str(root/'code/sim_server.py'),log=str(out/'sim.log'))
    try:
        with Client(a.socket,family='AF_UNIX') as conn:
            for i,wave in enumerate(plan['waves'],1):
                for spec in wave:execute(root,out,spec,'wave'+str(i),sim,conn,filehash(out/'protocol.json'))
            conn.send(None)
    finally:sim.close()
    summary(root,out,plan)


if __name__=='__main__':main()
