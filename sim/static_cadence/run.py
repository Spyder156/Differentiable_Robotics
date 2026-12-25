"""Execute both registered asymmetric clocks through the official motor on one assigned shard."""
import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from sim_client import Sim


def run(root,official,shard,socket):
    protocol=json.loads((root/'protocol.json').read_text())
    references=json.loads((root/'reference.json').read_text())
    dest=root/'native';dest.mkdir(exist_ok=True)
    sim=Sim(port=17964+shard,server=str(official/'code/sim_server.py'),log=str(root/'logs'/f'sim{shard}.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for row in protocol['cases']:
                if row['shard']!=shard:continue
                tid=row['task'];init=row['init'];ref=references[str(tid)]
                for duration in protocol['modes']:
                    out=dest/f't{tid:02d}_i{init:02d}_first{duration}.npz'
                    if out.exists():continue
                    obs=sim.fresh_reset('90',tid,init);sig=sim.fingerprint()
                    cameras=hashlib.sha256(obs['img'].tobytes()+obs['wrist'].tobytes()+obs['state'].tobytes()).hexdigest()
                    if (sig,cameras)!=(ref['reset'],ref['camera']):raise ValueError('Different physical start')
                    q=[];cuts=[];plans=[];actions=[];front=[];wrist=[];times=[]
                    for t in range(obs['max_steps']):
                        if t%12==0:
                            front.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy());times.append(t)
                        if t%16 in (0,duration):
                            key=f'fclock/{tid}/{init}/{len(cuts)}'
                            seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
                            conn.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'],seed=seed))
                            plan=conn.recv()
                            if plan.shape!=(10,7) or not np.isfinite(plan).all():raise ValueError('Invalid motor plan')
                            if t==0 and hashlib.sha256(plan.tobytes()).hexdigest()!=ref['proposal']:raise ValueError('First proposal differs')
                            cuts.append(t);plans.append(plan)
                        cmd=plans[-1][t-cuts[-1]].copy();q.append(obs['state']);actions.append(cmd);obs.update(sim.step(cmd))
                        if obs['done']:break
                    n=len(actions)
                    if hashlib.sha256(np.asarray(actions[:8]).tobytes()).hexdigest()!=ref['controls8']:raise ValueError('First 8 commands differ')
                    front.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy());times.append(n)
                    tmp=out.with_suffix('.part')
                    with tmp.open('wb') as f:
                        np.savez_compressed(f,task=tid,init=init,mode=f'first{duration}',success=bool(obs['success']),steps=n,
                            sim_digest=sig,camera_digest=cameras,cuts=cuts,plans=np.stack(plans),action=np.stack(actions),q=np.stack(q),
                            rgb=np.stack(front),wrist=np.stack(wrist),frame_times=times,scores=np.full(n,np.nan))
                    tmp.replace(out);print(row['task'],duration,flush=True)
            conn.send(None)
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path)
    p.add_argument('shard',type=int);p.add_argument('socket');a=p.parse_args();run(a.root,a.official,a.shard,a.socket)
