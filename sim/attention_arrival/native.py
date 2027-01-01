"""Execute the predeclared five native alternatives on one official shared π0.5 service."""
import argparse
from collections import deque
import fcntl
import hashlib
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import time

import numpy as np
import torch
from adapter import Arrival
from attention_motor import Refiner
from attention_rollout_native import atomic_npz,sha,inputs
from foundation_data import history,fetch,stable
from sim_client import Sim


def perturb(case,t,command,requested):
    action=command.copy()
    k=case['fork']-t
    if 0<k<=8:
        if case['shift']=='lag':
            action=requested[t-4].copy()
        if case['shift']=='drift':
            axis=case['axis']
            action[axis]=np.clip(action[axis]+.45*case['sign'],-1,1)
    if 0<k<=4 and case.get('perturb',0):
        action[0]=np.clip(action[0]+.15*case['perturb'],-1,1)
    return action


def run(env,server,case,arm,parent,editors,immutable):
    obs=env.fresh_reset(case['suite'],case['task'],case['layout'])
    lang=obs['task'];parent.set_goal_text(lang);maximum=int(obs['max_steps'])
    initial=env.fingerprint()
    qhist=[];fh=[];wh=[];frames=[];ft=[];actions=[];requested=[]
    qt=[];seeds=[];proposals=[];ut=[];plans=[];kinds=[];bases=[];slots=[]
    buf=deque(maxlen=5);qb=deque(maxlen=5);nine=deque(maxlen=9)
    reached=False;fork_state='';ex=None;fork=case['fork'];inspects=[];extra=[]
    cached_count=0;arrival_count=0;stale_count=0;last=None
    for t in range(maximum+1):
        pair=(obs['img'],obs['wrist']);q=obs['state'].copy()
        buf.append(pair);qb.append(q);nine.append(pair)
        qhist.append(q);fh.append(sha(pair[0]));wh.append(sha(pair[1]))
        if t%8==0 or obs.get('done',False) or t in (fork,maximum):
            ft.append(t);frames.append(np.stack(pair)[:,::4,::4].copy())
        if t==maximum or obs.get('done',False):break
        regular=t%8==0;kind='regular' if regular else None
        if t==fork:
            assert t-last==4
            images,robot=inputs(buf,qb);inspection=parent.inspect(images,robot,base,passes=1)
            inspects.append(t);reached=True;fork_state=env.fingerprint()
            if arm=='carry':
                imgs9=history(list(nine),[q,q])[0]
                assert imgs9.shape==(9,2,64,64,3) and np.array_equal(imgs9[::2][-3:],images)
                ex=dict(id=case['id'],suite=case['suite'],task=case['task'],layout=case['layout'],
                        band=case['band'],tick=t,age=4,reached=True,instruction=lang,
                        rgb=images,rgb9=imgs9,rgb5=imgs9[::2],q=q,previous=actions[-1],
                        q9=np.stack(qhist[-9:]),prev9=np.stack(actions[-9:]),robot=robot,
                        z_obs=inspection['z_obs'],h=inspection['h'],held=active.copy(),base=base.copy(),
                        launch_rgb=launch_rgb.copy(),applied_four=np.stack(actions[-4:]),
                        protocol=immutable['protocol'],model_sha=immutable['parent'])
            elif arm=='refresh':
                regular=True;kind='extra_refresh';extra.append(t)
            elif arm=='extra_pass':
                active=parent.finish(cache);kind='cached_second';cached_count+=1;extra.append(t)
            else:
                assert arm in ('arrival','stale')
                editor,alpha=editors[arm]
                before=active.copy()
                active=editor.correct(launch_rgb,images,robot,parent.goal_index,cache,before,np.stack(actions[-4:]),alpha)
                assert np.array_equal(active[:4],before[:4]) and np.isfinite(active).all()
                kind=arm+'_suffix'
                arrival_count+=arm=='arrival';stale_count+=arm=='stale';extra.append(t)
        if regular:
            seed=stable(('attention-motion-v1',case['suite'],case['task'],case['layout'],t))
            base=fetch(server,*pair,q,lang,seed);qt.append(t);seeds.append(seed);proposals.append(base.copy())
            launch_rgb,robot=inputs(buf,qb)
            active,cache=parent.begin(launch_rgb,robot,base);last=t
        if kind is not None:
            ut.append(t);plans.append(active.copy());kinds.append(kind);bases.append(last)
        slot=t-last;assert 0<=slot<10
        command=np.array(active[slot],dtype=np.float32,copy=True)
        assert np.isfinite(command).all()
        a=perturb(case,t,command,requested)
        requested.append(command);actions.append(a);slots.append(slot)
        obs=env.step(a)
    env._send({'cmd':'attention_terminal'});official=bool(env._recv()['success']);assert official==bool(obs.get('done',False))
    if arm=='carry' and ex is None:
        ex={k:case[k] for k in ('id','suite','task','layout','band')}
        ex.update(tick=fork,reached=False,instruction=lang,protocol=immutable['protocol'],model_sha=immutable['parent'])
    rec=dict(id=case['id'],suite=case['suite'],task=case['task'],layout=case['layout'],arm=arm,
             goal=official,steps=t,max_steps=maximum,instruction=lang,initial=initial,end=env.fingerprint(),
             fork_state=fork_state,candidate=fork,reached=reached,condition=case['condition'],
             shift=case['shift'],perturb=case.get('perturb',0),axis=case.get('axis',-1),sign=case.get('sign',0),
             q=np.stack(qhist),a=np.stack(actions),requested=np.stack(requested),front_hash=fh,wrist_hash=wh,
             frames=frames,frame_ticks=ft,pi_ticks=qt,seeds=np.array(seeds,dtype='u8'),proposals=proposals,
             plan_ticks=ut,plans=plans,update_kind=kinds,source_query=bases,slot=slots,inspect_ticks=inspects,
             event_ticks=extra,cached_passes=cached_count,arrival_passes=arrival_count,stale_passes=stale_count,
             motor_passes=len(qt)+cached_count+arrival_count+stale_count,adapter_frame_encodes=arrival_count+stale_count,
             new_camera_passes=arrival_count,stale_camera_passes=stale_count,
             protocol=immutable['protocol'],parent=immutable['parent'],adapter_sha=immutable.get(arm,''))
    return rec,ex


def main():
    p=argparse.ArgumentParser();p.add_argument('--slot',type=int,required=True);args=p.parse_args()
    torch.set_num_threads(1)
    base=Path('/workspace/attention_native');root=Path('/workspace/attention_arrival')
    spec=json.loads((root/'deployment.json').read_text());assert sha_file(Path(__file__))==spec['native']
    parent_path=base/'models/two_11.pt';assert sha_file(parent_path)==spec['parent']
    parent=Refiner.load(parent_path,'cpu');eds={}
    for arm in ('arrival','stale'):
        path=root/'fit'/(arm+'_11.pt');rc=json.loads(path.with_suffix('.json').read_text())
        assert sha_file(path)==rc['sha']==spec[arm]
        model=Arrival(parent,stale=arm=='stale')
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval();eds[arm]=(model,rc['alpha'])
    server=Client(str(base/'pi.sock'),family='AF_UNIX')
    env=Sim(28400+args.slot,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(base/'code/sim_checked.py'),log=str(root/f'engine_{args.slot}.log'))
    try:
        for group in spec['groups']:
            split=group['split'];key=group['group'];done=root/'completed'/split/key
            if done.exists():continue
            lock=root/'locks'/split/key;lock.parent.mkdir(exist_ok=True,parents=True)
            with lock.open('a') as handle:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if done.exists():continue
                for c in group['cases']:
                    for arm in spec['arms'][split]:
                        out=root/'outputs'/split/(c['id']+'__'+arm+'.npz')
                        if out.exists():continue
                        rec,ex=run(env,server,c,arm,parent,eds,spec)
                        if ex is not None:atomic_npz(root/'exposed'/split/(c['id']+'.npz'),ex)
                        atomic_npz(out,rec)
                done.parent.mkdir(exist_ok=True,parents=True);done.touch()
                print(split,key,'complete',flush=True)
    finally:
        server.close();env.close()


def sha_file(path):return hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':main()
