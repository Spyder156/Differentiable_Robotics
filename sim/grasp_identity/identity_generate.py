"""Generate, lock and replay physically matched two-goal mug histories."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from twin import Twin,MUGS,GOALS
from generate import save_npz,write_json

SPLITS={'train':range(30),'validation':range(30,38),'test':range(38,50)}


def fingerprint(env,rgb,proprio,action):
    h=hashlib.sha256()
    for arr in [env.env.get_sim_state(),env.sim.data.ctrl,env.sim.data.qacc_warmstart,
                env.env.robots[0].controller.goal_pos,env.env.robots[0].controller.goal_ori,rgb,proprio,action]:
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def restore(env,init,rep,digest=None):
    rgb,proprio,act,uv=env.history(init,rep)
    actual=fingerprint(env,rgb,proprio,act)
    if digest is not None and actual!=digest:raise RuntimeError(f'Bad fork: {init}, {rep}')
    return rgb,proprio,act,uv,actual


def manifest(folder,split):
    with (folder/(split+'.mutex')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        rows=[]
        for p in sorted((folder/'rows'/split).glob('*.json')):
            rows.extend(json.loads(p.read_text()))
        tmp=folder/(split+'.tmp')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows));tmp.replace(folder/(split+'.jsonl'))


def make(folder,split,shard,shards):
    for d in ['prefixes','private','rows/'+split,'training_landmarks']:
        (folder/d).mkdir(parents=True,exist_ok=True)
    env=Twin(folder)
    try:
        for init in SPLITS[split]:
            for rep in range(4):
                if (4*init+rep)%shards!=shard:continue
                uid=f'i{init:03d}_s{rep:02d}'
                final=folder/'rows'/split/(uid+'.json')
                if final.exists():continue
                rgb,q,a,uv,digest=restore(env,init,rep)
                save_npz(folder/'prefixes'/(uid+'.npz'),rgb=rgb,proprio=q,prev_action=a,decision_idx=np.int32(len(rgb)-1))
                if split=='train':
                    save_npz(folder/'training_landmarks'/(uid+'.npz'),rgb=rgb[::4],uv=uv[::4],init=init)
                write_json(folder/'private'/(uid+'.json'),dict(init=init,rep=rep,digest=digest))
                rows=[dict(id=uid+'_'+color,group=init,split=split,instruction=goal,path='prefixes/'+uid+'.npz',
                           init=init,seed=rep) for color,goal in zip(['white','red'],GOALS)]
                if split!='test':
                    targets=[env.target(x)[:2].tolist() for x in MUGS]
                    cont=env.execute(None)
                    for j,name in enumerate(MUGS):
                        restore(env,init,rep,digest)
                        result=env.execute(name)
                        rows[j].update(continue_success=int(cont[j]),replan_success=int(result[j]),retry_xy=targets[j])
                write_json(final,rows);manifest(folder,split)
                print(split,uid,flush=True)
    finally:env.env.close()


def replay(folder, choices, out,shard,shards,visual=False):
    if not choices.is_file():raise FileNotFoundError(choices)
    lock=json.loads(choices.read_text())
    base=sorted({r['id'].rsplit('_',1)[0] for r in lock['rows']})
    targets={r['id']:r['retry_xy'] for r in lock['targets']} if visual else {}
    out.mkdir(exist_ok=True,parents=True)
    env=Twin(folder)
    try:
        for k,uid in enumerate(base):
            if k%shards!=shard:continue
            dest=out/(uid+'.json')
            if dest.exists():continue
            meta=json.loads((folder/'private'/(uid+'.json')).read_text())
            results=[];image=[]
            for action in [None,*MUGS]:
                rgb,_,_,_,_=restore(env,meta['init'],meta['rep'],meta['digest'])
                env.record=False
                xy = None if not visual or action is None else targets[uid + ('_white' if action == MUGS[0] else '_red')]
                result=env.execute(action,xy)
                image.append(np.ascontiguousarray(env.obs['agentview_image'][::-1,::-1]))
                results.append(result)
            save_npz(out/(uid+'.npz'),rgb=np.stack([rgb[-1],*image]))
            write_json(dest,dict(prefix=uid,states_verified=3,success=results,verified_fork=meta['digest'],visual=visual))
            print('physical branches',uid,results,flush=True)
    finally:env.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--split',choices=SPLITS)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--visual',action='store_true');p.add_argument('--lock',type=Path);p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.split:make(args.root,args.split,args.shard,args.shards)
    else:replay(args.root,args.lock,args.out,args.shard,args.shards,args.visual)
