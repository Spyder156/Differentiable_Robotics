"""Restore precedents, deploy one actor per physical fork, score only using the native predicate."""
from pathlib import Path
from multiprocessing.connection import Client
import argparse,json,os
import numpy as np
from actor import Actor
from world import World,MUGS,PLATE

def branch(env,actor,group,rep,cond,goal,retry,dynamic,digest=None):
    rgb,q,prev,match,initial=env.prefix(group,rep,cond)
    if digest is not None and digest!=match:raise ValueError('Physical reset differs before first learned action')
    actor.start(rgb,q[-1],prev[-1],goal,retry)
    imgs=[rgb[-1]];timestamps=[0];allq=[];actions=[];cal=[];events=[];native_targets=[];native_ticks=[]
    for t in range(actor.duration):
        if retry and dynamic=='approached_mug_shift' and t==43:
            name=env.nominal_name
            held=bool(env.env.env._check_grasp(env.env.robots[0].gripper,env.objects[name]))
            if not held:
                displacement=np.array([0.,.060*(-1 if group%2 else 1)])
                env.translate(name,displacement)
                events.append(dict(t=t,target='approached_mug',world_delta=displacement.tolist()))
        if dynamic=='plate_shift' and t==(120 if retry else 15):
            displacement=np.array([0.,.082*(-1 if group%2 else 1)])
            env.translate(PLATE,displacement);events.append(dict(t=t,target='plate',world_delta=displacement.tolist()))
        frame=env.rgb();state=env.state();cmd=actor.step(frame,state,t)
        if t%6==0 or t in (15,43,120):
            native_ticks.append(t);native_targets.append(env.positions().copy())
        allq.append(state);actions.append(cmd.copy());env.step(cmd)
        if (t+1)%12==0 or t+1==actor.duration:imgs.append(env.rgb());timestamps.append(t+1)
        if t in (0,42,62,108,140):
            actual=env.positions()
            cal.append(dict(t=t,target_error_mm=float(1000*np.linalg.norm(actual[goal,:2]-actor.target)),plate_error_mm=float(1000*np.linalg.norm(actual[2,:2]-actor.plate[:2]))))
    success=[env.success(name)for name in MUGS]
    return match,initial,success,dict(rgb=imgs,ticks=timestamps,q=allq,action=actions,observations=actor.observations,diagnostic_xyz=native_targets,diagnostic_ticks=native_ticks),events,cal,(rgb,q,prev)

def run(args):
    root=args.root;groups=[int(g)for g in args.groups.split(',')];folder=root/args.out;folder.mkdir(exist_ok=True,parents=True)
    env=World(root/args.state_bank);vision=Client(os.getenv('RECOVERY_VISION_SOCKET','/tmp/dec28_recovery_vision.sock'),family='AF_UNIX')
    actor=Actor(root,args.method,vision);ix=-1
    gate=Client('/tmp/dec28_recovery_gate.sock',family='AF_UNIX') if args.online else None
    # Each gate sees one instructed request per prospective history, in native-shard order.
    # Its ledger never receives the other-color score or future scores.
    count_total=len(groups)*args.reps*len(args.conditions.split(','))
    shard_total=len(range(args.shard,count_total,args.shards))
    sizes=[len(range(s,count_total,args.shards))for s in range(args.shards)]
    prefix_sizes=np.r_[0,np.cumsum(sizes)]
    budget=int(prefix_sizes[args.shard+1]//2-prefix_sizes[args.shard]//2)
    used={};seen=0
    def recover_quota(seal):
        nonlocal seen
        for key,value in seal['online_quota']['decision'].items():used[key]=used.get(key,0)+int(value)
        seen+=1
    try:
        for g in groups:
            for rep in range(args.reps):
                for case in args.conditions.split(','):
                    ix+=1
                    if ix%args.shards!=args.shard:continue
                    cond,dynamic=case.split(':');stem=f'g{g:02}_r{rep}_{cond}_{dynamic}';dst=folder/(stem+'.json')
                    if dst.exists():
                        if gate:recover_quota(json.loads((folder/(stem+'_precommit.lock')).read_text()))
                        continue
                    dig=None;record=[]
                    choices=([-1,0,1]if not args.force_only else [0,1])
                    online=None;predictions={}
                    if gate:
                        rgb,q,a,dig,_=env.prefix(g,rep,cond);gate.send((rgb.tobytes(),q.tolist(),a.tolist()));predictions=gate.recv()
                        # Choose the deployed online arm and instruction from manifest indices, independent of outcomes.
                        test_goal=(g+rep//2)%2
                        readers=['raw_signed_ensemble','raw_scalar_ensemble','guard_straight_signed_ensemble','guard_prediction_scalar_ensemble']
                        deployed=readers[(g+rep)%len(readers)]
                        primary=test_goal if predictions[deployed]['utility'][test_goal] else -1
                        online=dict(reader=deployed,goal=test_goal,selected=primary,rule='source utility threshold')
                        left=shard_total-seen
                        quota={}
                        for k,v in predictions.items():
                            room=budget-used.get(k,0)
                            quota[k]=False if room==0 else True if room==left else bool(v['median'][test_goal])
                        quota=dict(goal=test_goal,decision=quota,shard=args.shard,ordinal=seen,shard_total=shard_total,shard_budget=budget)
                        seal=folder/(stem+'_precommit.lock')
                        body=json.dumps(dict(digest=dig,online=online,predictions=predictions,online_quota=quota),sort_keys=True)
                        if seal.exists() and seal.read_text()!=body:raise ValueError('Online choice changed on replay')
                        if not seal.exists():seal.write_text(body)
                        recover_quota(dict(online_quota=quota))
                        choices=[primary]+[v for v in choices if v!=primary]
                    for chosen in choices:
                        goal=max(chosen,0);dig,initial,succ,trace,events,cal,prefix=branch(env,actor,g,rep,cond,goal,chosen>=0,dynamic,dig)
                        pp=folder/(stem+f'_b{chosen+1}.npz')
                        with pp.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**trace)
                        pp.with_suffix('.part').replace(pp)
                        record.append(dict(chosen=chosen,success=succ,events=events,diagnostic_errors=cal))
                    with (folder/(stem+'_prefix.part')).open('wb') as f:np.savez_compressed(f,rgb=prefix[0],proprio=prefix[1],prev_action=prefix[2])
                    (folder/(stem+'_prefix.part')).replace(folder/(stem+'_prefix.npz'))
                    tmp=dst.with_suffix('.json.part');tmp.write_text(json.dumps(dict(group=g,rep=rep,condition=cond,disturbance=dynamic,digest=dig,initial=initial,method=args.method,branches=record,online=online)));tmp.replace(dst)
                    print(stem,[r['success']for r in record],flush=True)
        if gate:assert seen==shard_total and all(v==budget for v in used.values())
    finally:
        if gate:gate.close()
        vision.close();env.env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out');p.add_argument('--groups',required=True);p.add_argument('--reps',type=int,default=4)
    p.add_argument('--conditions',default='nominal:none,empty:none');p.add_argument('--state-bank',default='source');p.add_argument('--method',choices=['neural','affine','stale','direct','relative','relative_stale'],required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--force-only',action='store_true');p.add_argument('--online',action='store_true');run(p.parse_args())
