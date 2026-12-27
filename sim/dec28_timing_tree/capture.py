"""Enumerate real simulator futures for two causal binary renewal choices."""
import argparse
import io
import json
from pathlib import Path
import numpy as np
from closed_reach import Camera, Servo, packet, rez


def run(a):
    from sim_client import Sim
    cfg=json.loads((a.folder/'protocol.json').read_text())
    xy=np.asarray(cfg['commands_xy']);controls=np.zeros((len(xy),7),np.float32);controls[:,:2]=xy;controls[:,-1]=-1
    with np.load(a.base/'bank.npz') as b:motor=Servo(b['inertia_starts'],b['inertia_effects'],xy)
    camera=Camera(a.base/'offgrid_stream.py',a.folder/'camera.log')
    sim=Sim(port=a.port,server=str(a.server),log=str(a.folder/'sim.log'))
    cases=[c for c in cfg['cases'] if c['split']==('test' if a.part=='verify' else a.part)]
    if a.part=='verify':cases=cases[:8]
    skip=set(a.skip.split(','))
    policy=None
    if a.part=='verify':
        if a.values:
            from values import ValueOnline
            policy=ValueOnline(a.folder,a.base)
        else:
            from fit import Online
            policy=Online(a.folder)
    try:
        for c in cases:
            if c['key'] in skip:continue
            with np.load(a.episodes/c['donor']) as f:prefix=list(f['a'][:c['history']])+[controls[0]]*4
            def reset():
                first=sim.fresh_reset(c['suite'],c['task'],c['init']);initial=sim.fingerprint()
                for u in prefix:obs=sim.step(u)
                return obs,initial,sim.fingerprint(),first['task']
            obs,initial,fork,instruction=reset();start=rez(obs['img']);q_start=obs['state'].copy()
            def applied(cmd,t):
                u=controls[cmd].copy();phase=t%16
                if (c['condition']=='early_gain' and 2<=phase<8) or (c['condition']=='late_gain' and 8<=phase<14):
                    u[:2]*=c['gain']
                return u
            for t in range(32):obs=sim.step(applied(c['reference'][t//16],t))
            goal_image=rez(obs['img']);goal_q=obs['state'].copy()
            goal_z=camera(goal_image)['inertia'].astype(np.float32)
            memo={}
            def embed(rgb):
                k=rgb.tobytes()
                if k not in memo:memo[k]=camera(rgb)['inertia'].astype(np.float32)
                return memo[k]
            arms=(['signed','direct','lookahead'] if a.values else ['signed','direct']) if policy is not None else ['EE','EL','LE','LL','fixed8']
            rows=[];ends=[];pictures=[];cmds=[];cuts=[];fingers=[];states=[];goals=[]
            for i,arm in enumerate(arms):
                obs,init,fp,_=reset()
                if init!=initial or fp!=fork or not np.array_equal(rez(obs['img']),start) or not np.array_equal(obs['state'],q_start):
                    raise ValueError(('unmatched start',c['key'],arm))
                cmd=None;sample=[];branch_hist=[];issued=[];seq=[];renew=8 if arm=='fixed8' else None
                for t in range(32):
                    phase=t%16;block=t//16
                    if phase==0 or phase==renew:
                        cmd=motor.feedback(embed(rez(obs['img'])),goal_z);issued.append(t)
                        if phase==0:sample=[]
                    if phase in (0,2,4):
                        z=embed(rez(obs['img']))
                        sample.append(np.r_[z,obs['state'],controls[cmd]].astype(np.float32))
                        if phase==4:
                            branch_hist.append(np.stack(sample))
                            if policy is not None:
                                choice=policy.early(arm,branch_hist[-1],goal_z,block) if a.values else policy.early(arm,branch_hist[-1],goal_z)
                                renew=4 if choice else 12
                            elif arm!='fixed8':renew=4 if arm[block]=='E' else 12
                            if renew==4:
                                cmd=motor.feedback(z,goal_z);issued.append(t)
                    seq.append(cmd);obs=sim.step(applied(cmd,t))
                    if phase==15:renew=8 if arm=='fixed8' else None
                if len(issued)!=4 or issued!=sorted(set(issued)):raise ValueError((arm,issued))
                rows.append(branch_hist);ends.append(obs['state'].copy());pictures.append(rez(obs['img']));cmds.append(seq);cuts.append(issued)
                fingers.append(sim.fingerprint());states.append([init,fp])
            hist=np.array(rows)
            if policy is None:
                assert np.array_equal(hist[:,0],np.broadcast_to(hist[0,0],hist[:,0].shape))
                assert np.array_equal(hist[0,1],hist[1,1]) and np.array_equal(hist[2,1],hist[3,1])
            packet(c['key'],dict(arms=arms,history=hist[:, :, :, :],goal_z=goal_z,start_q=q_start,target_q=goal_q,final_q=np.array(ends),
                   rgb_start=start,rgb_goal=goal_image,rgb_ends=np.array(pictures),commands=np.array(cmds),cuts=np.array(cuts),end_fingerprint=fingers,
                   initial=initial,fork=fork,task_name=instruction,camera_version=json.dumps(camera.meta,sort_keys=True)))
    finally:sim.close();camera.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('part',choices=['train','val','test','verify']);p.add_argument('--skip',default='')
    p.add_argument('--values',action='store_true');p.add_argument('--port',type=int,default=22172);p.add_argument('--base',type=Path,default=Path('/dev/shm/dec28_closed_reach'));p.add_argument('--episodes',type=Path,default=Path('/dev/shm/dec27_repr/episodes'))
    p.add_argument('--server',type=Path,default=Path('/dev/shm/dec28_straight/code/sim_server.py'));run(p.parse_args())
