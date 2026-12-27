"""Execute paired camera-only native rollouts, streaming complete goals to HDD."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

from counterfactual_capture import receive as receive_npz, rez
from offgrid_stream import receive, send


class Camera:
    def __init__(self,program,log):
        self.log=open(log,'a')
        self.proc=subprocess.Popen([sys.executable,'-u',str(program),'worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
        self.meta=json.loads(receive(self.proc.stdout))

    def __call__(self,rgb):
        data=io.BytesIO();np.savez(data,rgb=rgb[None])
        send(self.proc.stdin,data.getvalue());blob=receive(self.proc.stdout)
        if blob is None:raise RuntimeError('Camera worker exited')
        with np.load(io.BytesIO(blob),allow_pickle=False) as f:
            return {k:f[k][0].astype(np.float64) for k in ('inertia','dino')}

    def close(self):
        self.proc.stdin.close();self.proc.wait(timeout=45);self.log.close()


class Servo:
    """This camera readout has no native state, labels or reference action input."""
    def __init__(self,starts,effects,commands):
        self.starts=starts.astype(np.float64);self.sd=self.starts.std(0).clip(.001)
        self.effects=effects.astype(np.float64);self.units=np.asarray(commands)/.18

    def predicted(self,z):
        dist=np.sum(((self.starts-z)/self.sd)**2,axis=-1)
        local=self.effects[np.argsort(dist,kind='stable')[:16]].mean(0)
        jac=np.stack([.5*(local[1]-local[2]),.5*(local[3]-local[4])])
        return local[0]+self.units@jac

    @staticmethod
    def choose(current,goal,effects):
        return int(np.argmin(np.sum((goal-current-effects)**2,axis=1)))

    def open_plan(self,start,goal):
        effects=self.predicted(start);z=start.copy();choices=[]
        for _ in range(4):
            cmd=self.choose(z,goal,effects);choices.append(cmd);z=z+effects[cmd]
        return choices

    def feedback(self,current,goal):
        return self.choose(current,goal,self.predicted(current))


def packet(key,arrays):
    stream=io.BytesIO();np.savez_compressed(stream,**arrays);b=stream.getvalue()
    meta=json.dumps(dict(key=key,length=len(b),sha=hashlib.sha256(b).hexdigest())).encode()
    out=sys.stdout.buffer;out.write(struct.pack('!I',len(meta)));out.write(meta);out.write(b);out.flush()


def acquire(args):
    from sim_client import Sim
    plan=json.loads((args.root/'protocol.json').read_text());xy=np.array(plan['commands_xy'])
    controls=np.zeros((len(xy),7),dtype=np.float32);controls[:,:2]=xy;controls[:,-1]=-1
    with np.load(args.root/'bank.npz') as f:
        worlds={k:Servo(f[k+'_starts'],f[k+'_effects'],xy) for k in ['dino','inertia']}
    camera=Camera(args.camera,args.root/'camera.log')
    sim=Sim(port=args.port,server=str(args.server),log=str(args.root/'simulator.log'))
    skip=set(args.skip.split(','));arms=plan['arms']
    def reset(case,prefix):
        obs=sim.fresh_reset(case['suite'],case['task'],case['init'])
        initial=sim.fingerprint();instruction=obs['task']
        for u in prefix:obs=sim.step(u)
        return (initial,sim.fingerprint(),rez(obs['img']),obs['state'].copy(),instruction)
    def roll(policy):
        state=[];photos=[];choices=[]
        last=None
        for block in range(4):
            cmd=policy(block,last);choices.append(cmd)
            for _ in range(8):
                obs=sim.step(controls[cmd]);state.append(obs['state'].copy())
            last=rez(obs['img']);photos.append(last)
        return np.stack(state),np.stack(photos),choices
    try:
        for case in plan['cases']:
            active=[g for g in range(4) if case['key']+f'_g{g}' not in skip]
            if not active:continue
            with np.load(args.episodes/case['donor']) as f:prefix=list(f['a'][:case['history_ticks']])+[controls[0]]*4
            for g in active:
                key=case['key']+f'_g{g}';u=case['goals'][g]
                ref=reset(case,prefix)
                target,images,_=roll(lambda t,last:u[t]);start_z=camera(ref[2]);goal_z=camera(images[-1])
                open_plans={enc:worlds[enc].open_plan(start_z[enc],goal_z[enc]) for enc in worlds}
                traj=[];photos=[];choices=[];seconds=[];fingerprints=[]
                for name in arms:
                    current=reset(case,prefix)
                    if ref[:2]!=current[:2] or not np.array_equal(ref[2],current[2]) or not np.array_equal(ref[3],current[3]):
                        raise ValueError('Independent native start mismatch: '+key+' '+name)
                    def act(t,last):
                        if name=='replay':return u[t]
                        if name=='hold':return 0
                        enc,kind=name.split('_')
                        if kind=='open':return open_plans[enc][t]
                        z=start_z[enc] if t==0 else camera(last)[enc]
                        return worlds[enc].feedback(z,goal_z[enc])
                    t0=time.perf_counter();q,im,selected=roll(act);seconds.append(time.perf_counter()-t0)
                    if name=='replay':
                        if not np.array_equal(target,q) or not np.array_equal(images,im):
                            raise ValueError('Privileged reach replay mismatch on '+key)
                    if name.endswith('feedback'):assert selected[0]==open_plans[name.split('_')[0]][0]
                    traj.append(q);photos.append(im);choices.append(selected);fingerprints.append(current[:2])
                packet(key,dict(rgb_start=ref[2],q_start=ref[3],rgb_target=images[-1],reference_images=images,reference_q=target,
                     reference_cmd=u,rgb=np.stack(photos),q=np.stack(traj),choices=choices,open_plans=np.array([open_plans[k] for k in ('dino','inertia')]),
                     elapsed_s=seconds,arms=arms,initial=ref[0],fork=ref[1],fingerprints=fingerprints,instruction=ref[4],camera=json.dumps(camera.meta,sort_keys=True)))
    finally:sim.close();camera.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('capture','receive'));p.add_argument('root',type=Path)
    p.add_argument('--episodes',type=Path,default=Path('/dev/shm/dec27_repr/episodes'));p.add_argument('--server',type=Path,default=Path('/dev/shm/dec28_straight/code/sim_server.py'))
    p.add_argument('--port',type=int,default=22144);p.add_argument('--camera',type=Path,default=Path('/dev/shm/dec28_straight/offgrid_stream.py'));p.add_argument('--skip',default='')
    args=p.parse_args()
    if args.mode=='capture':acquire(args)
    else:receive_npz(args.root)

