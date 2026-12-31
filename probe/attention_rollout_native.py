"""Real ordered-plan refinement, cached second pass and fresh official calls on live observations."""
import argparse
from collections import deque
import hashlib
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import time
import numpy as np
from foundation_data import history,fetch,stable
from sim_client import Sim


def sha(x):return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def atomic_npz(path,packet):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.part'+str(os.getpid()))
    with tmp.open('wb')as f:np.savez_compressed(f,**packet);f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def inputs(tape,states):
    pixels=([tape[0]]*(5-len(tape))+list(tape))[::2];qs=([states[0]]*(5-len(states))+list(states))
    return history(pixels,np.asarray(qs)[[0,3,4]])


def rollout(env,con,case,arm,refiner,depth,cadence,stage,selector=None,transform=None):
    obs=env.fresh_reset(case['suite'],case['task'],case['layout']);text=obs['task'];raw_goal=text
    if refiner is not None:
        refiner.set_goal_text(text)
    key=case.get('physical',case['id']);horizon=int(obs['max_steps']);prev=np.zeros(7,np.float32)
    initial=env.fingerprint();tape=deque(maxlen=5);states=deque(maxlen=5);wide_images=deque(maxlen=9);wide_states=deque(maxlen=9);wide_prev=deque(maxlen=9);chosen_block=-1;fork_state='';exposed=None
    actions=[];qhist=[];front=[];wrist=[];frames=[];pictures=[];origins=[];slots=[]
    queries=[];seeds=[];proposals=[];plans=[];updates=[];update_kind=[];update_base=[];passes=[];checks=[];utilities=[];events=[];cache=None;active=None;base=None;origin=None
    for t in range(horizon+1):
        tape.append((obs['img'],obs['wrist']));states.append(obs['state']);q=states[-1];wide_images.append(tape[-1]);wide_states.append(q.copy());wide_prev.append(prev.copy());qhist.append(q);front.append(sha(tape[-1][0]));wrist.append(sha(tape[-1][1]));
        if t%8==0 or obs.get('done',False) or t==horizon:frames.append(t);pictures.append(np.stack(tape[-1])[:,::4,::4].copy())
        if t==horizon or obs.get('done',False):break
        do_query=t%cadence==0;extra=False;changed='regular' if do_query else '';fork_now=stage=='fork' and t==case['fork']
        free=stage=='live' and t%10==4
        if fork_now or free:
            age=t-origin;assert age==4 and refiner is not None and cache is not None
            imgs,robot=inputs(tape,states);probed=refiner.inspect(imgs,robot,base,passes=1);checks.append(t)
            observed=dict(id=case['id'],suite=case['suite'],task=case['task'],layout=case['layout'],band=case.get('band',-1),tick=t,age=age,reached=True,instruction=text,rgb=imgs,robot=robot,q=q,previous=prev,z_obs=probed['z_obs'],h=probed['h'],held=active.copy(),base=base.copy())
            if fork_now:
                exposed=observed;fork_state=env.fingerprint();choice=arm
                nine=([wide_images[0]]*(9-len(wide_images))+list(wide_images));exposed['rgb9']=history(nine,np.array([q,q]))[0];exposed['rgb5']=exposed['rgb9'][::2];assert np.array_equal(exposed['rgb5'][-3:],imgs)
                exposed['q9']=np.stack(([wide_states[0]]*(9-len(wide_states))+list(wide_states)));exposed['prev9']=np.stack(([wide_prev[0]]*(9-len(wide_prev))+list(wide_prev)))
            else:
                method,target=arm.split('_',1);choice='carry';u=np.nan
                if method=='schedule':requested=t%40==14
                else:
                    scores=selector.score(observed['z_obs'],observed['h'],robot,active,t,age);u=float(scores[target]);requested=u>selector.prices[target]
                if chosen_block!=t//40 and (requested or t%40==34):choice=target;chosen_block=t//40
                utilities.append(u)
            if choice=='extra_pass':extra=True;changed='cached_second';events.append(t)
            elif choice=='refresh':do_query=True;changed='extra_refresh';events.append(t)
            else:assert choice=='carry'
        if do_query:
            if stage=='sentinel':seed=stable(('care-released',f"{case['suite']}_{case['task']}_{case['layout']}",t))
            else:seed=stable(('attention-motion-v1',case['suite'],case['task'],case['layout'],t))
            base=fetch(con,*tape[-1],q,text,seed);queries.append(t);seeds.append(seed);proposals.append(base.copy());origin=t
            if refiner is None:active=base.copy();cache=None;passes.append(0)
            else:
                imgs,robot=inputs(tape,states);active,cache=refiner.begin(imgs,robot,base)
                if depth==2:active=refiner.finish(cache)
                passes.append(depth)
            updates.append(t);update_kind.append(changed);update_base.append(origin);plans.append(active.copy())
        elif extra:
            assert depth==1 and cache is not None
            active=refiner.finish(cache);passes.append(1);updates.append(t);update_kind.append(changed);update_base.append(origin);plans.append(active.copy())
        slot=t-origin;assert 0<=slot<10;act=np.asarray(active[slot],dtype='f').copy();assert np.isfinite(act).all()
        if case.get('perturb') and case['fork']-4<=t<case['fork']:
            act[0]=np.clip(act[0]+.15*case['perturb'],-1,1)
        actions.append(act);origins.append(origin);slots.append(slot);prev=act;obs=env.step(act)
    env._send({'cmd':'attention_terminal'});official=env._recv();assert bool(official['success'])==bool(obs.get('done',False))
    rec=dict(id=case['id'],suite=case['suite'],task=case['task'],layout=case['layout'],arm=arm,exposure=case['exposure'],instruction=raw_goal,steps=t,horizon=horizon,goal=bool(official['success']),initial=initial,end=env.fingerprint(),a=np.asarray(actions),q=np.asarray(qhist),front_hash=np.asarray(front),wrist_hash=np.asarray(wrist),frame_ticks=np.asarray(frames),frames=np.asarray(pictures),pi_ticks=np.asarray(queries),seeds=np.asarray(seeds,dtype='u8'),proposals=np.asarray(proposals),plans=np.asarray(plans),plan_ticks=np.asarray(updates),update_kind=np.asarray(update_kind),source_query=np.asarray(update_base),passes=np.asarray(passes),inspect_ticks=np.asarray(checks),utilities=np.asarray(utilities),event_ticks=np.asarray(events),origin=np.asarray(origins),slot=np.asarray(slots),perturb=case.get('perturb',0),candidate=case.get('fork',-1),reached=exposed is not None,fork_state=fork_state)
    if stage=='fork' and exposed is None:exposed={k:case[k]for k in ('id','suite','task','layout','band')};exposed.update(tick=case['fork'],reached=False,instruction=text)
    return rec,exposed


def public_split(stage):return stage in ('fit','validation','test')

def main():
    args=argparse.ArgumentParser();args.add_argument('--root',type=Path,required=True);args.add_argument('--jobs',type=Path,required=True);args.add_argument('--index',type=int,default=0);args.add_argument('--width',type=int,default=1);args.add_argument('--port',type=int,required=True);a=args.parse_args()
    root=a.root;spec=json.loads(a.jobs.read_text());assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==spec['producer'];jobs=spec['jobs'];stage=spec['stage'];group=spec['group'];inputs=root/'models';actors={};selectors={}
    import torch
    torch.set_num_threads(1)
    con=Client(str(root/'pi.sock'),family='AF_UNIX');env=Sim(a.port+a.index,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(root/'code/sim_checked.py'),log=str(root/f'engine_{a.port+a.index}.log'))
    try:
        for j,job in enumerate(jobs):
            if j%a.width!=a.index:continue
            case=job['case'];arm=job['arm'];key=job.get('model');depth=job['depth'];cadence=job['cadence'];selection=None
            dest=root/'outputs'/group/f"{case['id']}__{arm}.npz"
            if dest.is_file():continue
            if key and key not in actors:
                from attention_motor import Refiner
                actors[key]=Refiner.load(inputs/(key+'.pt'),device='cpu')
            if stage=='live' and not arm.startswith('schedule_'):
                family=arm.split('_')[0]
                if family not in selectors:
                    from attention_selector_runtime import Selector
                    selectors[family]=Selector(root/'selector/selector_weights.npz',method=family)
                selection=selectors[family]
            rec,ex=rollout(env,con,case,arm,actors.get(key),depth,cadence,stage,selection)
            rec.update(model=key or 'released',depth=depth,cadence=cadence,protocol=spec['protocol'],model_sha=spec['model_sha'].get(key,''),sim_code_sha=spec['producer'])
            if stage=='fork' and arm=='carry':
                ex.update(model_sha=spec['model_sha'][key],protocol=spec['protocol']);atomic_npz(root/'exposed'/group/(case['id']+'.npz'),ex)
            atomic_npz(dest,rec);print(case['id'],arm,'complete',flush=True)
    finally:con.close();env.close()

if __name__=='__main__':main()
