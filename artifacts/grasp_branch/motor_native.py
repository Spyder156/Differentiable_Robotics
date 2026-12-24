"""Record continuous twin-mug teacher actions and replace them with an independently trained motor model."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from identity_generate import SPLITS, restore
from twin import GOALS, MUGS, Twin
from generate import save_npz,write_json


def path_name(choice):
    return ('continue','white','red')[choice+1]


def context(env, decision_q, choice, xy):
    target=decision_q[:2] if choice<0 else xy
    return dict(decision_q=np.asarray(decision_q,np.float32),plate=env.plate.astype('float32'),
                target_xy=np.asarray(target,np.float32),replan=np.bool_(choice>=0))


def collect(env, archive, uid, init, rep, split):
    dest=archive/'motor'/'demos'/split
    dest.mkdir(exist_ok=True,parents=True)
    meta=json.loads((archive/'private'/(uid+'.json')).read_text())
    for choice in (-1,0,1):
        out=dest/f'{uid}_{path_name(choice)}.npz'
        if out.exists():continue
        _,q,ac,_,digest=restore(env,init,rep,meta['digest'])
        point=env.target(MUGS[choice])[:2] if choice>=0 else q[-1,:2]
        ctx=context(env,q[-1],choice,point)
        qlog=[];prevlog=[];actions=[]
        native=env.step
        def record(a):
            qlog.append(env.state());prevlog.append(actions[-1] if actions else ac[-1]);actions.append(a.copy())
            native(a)
        env.step=record
        try:
            bits=env.execute(None if choice<0 else MUGS[choice])
        finally:
            env.step=native
        success=any(bits) if choice<0 else bits[choice]
        save_npz(out,**ctx,q=np.array(qlog,np.float32),prev=np.array(prevlog,np.float32),action=np.array(actions,np.float32),
                 success=np.int32(success),success_by_color=np.array(bits,dtype=np.uint8),init=np.int32(init),
                 rep=np.int32(rep),verified_fork=digest)
    print('teacher',split,uid,flush=True)


def replay(env,archive,uid,init,rep,ctrl,trial_targets,out,private):
    meta=json.loads((private/(uid+'.json')).read_text())
    final=out/(uid+'.json')
    if final.exists():return
    bits=[];results=[]
    for choice in (-1,0,1):
        rgb,q,ac,_,digest=restore(env,init,rep,meta['digest'])
        name=path_name(choice)
        xy=trial_targets.get(uid+'_'+name) if choice>=0 else q[-1,:2]
        if xy is None:raise ValueError('Missing sealed camera prediction for '+uid)
        ctx=context(env,q[-1],choice,xy)
        if ctrl is None:
            native=env.step;frames=[rgb[-1]];commands=[];states=[]
            def record(action):
                states.append(env.state());commands.append(np.asarray(action,dtype=np.float32))
                native(action)
                if len(commands)%12==0:frames.append(np.ascontiguousarray(env.obs['agentview_image'][::-1,::-1]))
            env.step=record
            try:
                success=env.execute(None if choice<0 else MUGS[choice],None if choice<0 else xy)
            finally:
                env.step=native
            if len(commands)%12:frames.append(np.ascontiguousarray(env.obs['agentview_image'][::-1,::-1]))
            save_npz(out/f'{uid}_{name}.npz',rgb=np.stack(frames),action=np.stack(commands),q=np.stack(states),**ctx)
            bits.append(success);results.append(dict(action=name,steps=len(commands),verified_fork=digest))
            continue
        ctrl.reset(ctx['decision_q'],ctx['plate'],ctx['target_xy'],bool(ctx['replan']))
        prev=ac[-1];horizon=117 if choice<0 else 230;frames=[rgb[-1]];commands=[];states=[]
        for t in range(horizon):
            current=env.state()
            action=np.asarray(ctrl.step(current,prev,t),dtype=np.float32)
            if action.shape!=(7,) or not np.isfinite(action).all() or np.abs(action).max()>1.0001:
                raise ValueError(f'Invalid learned action at {uid}, {name}, {t}: {action}')
            env.step(action.copy());prev=action.copy()
            commands.append(action.copy());states.append(current)
            if (t+1)%12==0 or t+1==horizon:frames.append(np.ascontiguousarray(env.obs['agentview_image'][::-1,::-1]))
        success=[bool(env.success(k)) for k in MUGS]
        save_npz(out/f'{uid}_{name}.npz',rgb=np.stack(frames),action=np.stack(commands),q=np.stack(states),**ctx)
        bits.append(success);results.append(dict(action=name,steps=horizon,verified_fork=digest))
    write_json(final,dict(prefix=uid,verified_fork=meta['digest'],states_verified=3,success=bits,actions=results))
    print('learned execution',uid,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('stage',choices=('collect','replay','prefix'))
    p.add_argument('--split',choices=SPLITS,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--targets',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--model-code',type=Path);p.add_argument('--scripted',action='store_true')
    p.add_argument('--private',type=Path);p.add_argument('--reps',type=int,nargs='+',default=[0,1,2,3]);a=p.parse_args()
    if a.stage=='collect' and a.split=='test':raise ValueError('Held-out scene collection cannot be used for teacher fitting')
    if a.stage=='replay':
        ctrl=None
        if not a.scripted:
            sys.path.insert(0,str(a.model_code.resolve()))
            from motor_policy import make_controller
            ctrl=make_controller(a.checkpoint)
        targets={r['id']:r['retry_xy'] for r in json.loads(a.targets.read_text())['targets']}
        a.out.mkdir(exist_ok=True,parents=True)
    env=Twin(a.root)
    try:
        for init in SPLITS[a.split]:
            for k,rep in enumerate(a.reps):
                if (init*len(a.reps)+k)%a.shards!=a.shard:continue
                uid=f'i{init:03d}_s{rep:02d}'
                if a.stage=='collect':collect(env,a.root,uid,init,rep,a.split)
                elif a.stage=='replay':replay(env,a.root,uid,init,rep,ctrl,targets,a.out,a.private or a.root/'private')
                else:
                    for folder in ('prefixes','private','rows'):(a.out/folder).mkdir(exist_ok=True,parents=True)
                    final=a.out/'rows'/(uid+'.json')
                    if final.exists():continue
                    rgb,q,ac,_,digest=restore(env,init,rep)
                    save_npz(a.out/'prefixes'/(uid+'.npz'),rgb=rgb,proprio=q,prev_action=ac,decision_idx=np.int32(len(rgb)-1))
                    write_json(a.out/'private'/(uid+'.json'),dict(init=init,rep=rep,digest=digest))
                    write_json(final,[dict(id=uid+'_'+color,group=init,split=a.split,instruction=goal,path='prefixes/'+uid+'.npz',init=init,seed=rep) for color,goal in zip(('white','red'),GOALS)])
    finally:
        env.env.close()


if __name__=='__main__':
    main()
