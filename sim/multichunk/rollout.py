"""Matched native LIBERO rollouts for the original anchor and trained chunk policies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from native_anchor import AnchorAssets
from sim_client import Sim

ROOT = Path('/workspace/aktok/multichunk')


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def as_array(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def save_json(path,row):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,allow_nan=False))
    tmp.replace(path)


def episode_name(row):
    return f"{row['suite']}_t{row['task']:02d}_i{row['init']:02d}"


class Episode:
    def __init__(self,spec,sim,assets,policy):
        self.spec,self.sim = spec,sim
        self.obs=sim.reset(str(spec['suite']),int(spec['task']),int(spec['init']))
        self.task_id=assets.task_id(self.obs['task'])
        if int(spec.get('task_index',self.task_id))!=self.task_id:
            raise ValueError('Mismatch between manifest and native task-language lookup')
        expected='heldout_instruction' if self.task_id<10 else 'training_instruction'
        self.exposure=spec.get('task_exposure',expected)
        if (self.task_id<10)!=(str(spec['suite'])=='10'):
            raise ValueError('Dataset instruction split differs from the expected native suite')
        self.instruction=self.obs['task']
        self.horizon=self.obs['max_steps']
        self.start_digest=sha256(self.obs['img'].tobytes()+self.obs['state'].tobytes()).hexdigest()
        self.anchor_state=assets.state(self.task_id)
        self.policy=policy
        self.clock_seed=int.from_bytes(sha256(('clock-v1/'+episode_name(spec)).encode()).digest()[:4],'little')
        if policy is not None:
            policy.reset(self.task_id,seed=self.clock_seed)
        self.previous=np.zeros(7,np.float32)
        self.actions=[];self.states=[];self.starts=[];self.scores=[];self.z=[];self.enriched=[]
        self.destinations=[];self.moves=[];self.rgb=[];self.frame_steps=[]
        self.success=False;self.done=False
        self.shadow_error=[];self.logits=[];self.thresholds=[];self.ages=[]

    def frame(self,t):
        self.rgb.append(self.obs['img'][::2,::2].copy())
        self.frame_steps.append(t)

    def action(self,feature,assets,args,inertia_encoder=None):
        t=len(self.actions)
        z=self.anchor_state.observe(feature)
        if self.policy is None:
            normalized,info=self.anchor_state.command()
        else:
            state=torch.as_tensor(self.obs['state'],device=z.device,dtype=torch.float32)
            prior=torch.as_tensor(self.previous,device=z.device,dtype=torch.float32)
            extra={} if inertia_encoder is None else {'inertia':inertia_encoder(self.obs['img'])}
            normalized,info=self.policy.step(z,state,prior,**extra)
            self.enriched.append(as_array(self.policy.local[-1]).astype(np.float16))
        action=assets.native_action(normalized).reshape(7)
        if args.shadow_anchor:
            old,_=self.anchor_state.command()
            self.shadow_error.append(np.abs(action-assets.native_action(old)))
        self.logits.append(float(info.get('logit',np.nan)))
        self.thresholds.append(float(info.get('threshold',np.nan)))
        self.ages.append(int(info['age']))
        if t%args.frame_stride==0:
            self.frame(t)
        self.z.append(as_array(z).astype(np.float16))
        self.states.append(self.obs['state'].copy())
        self.actions.append(action.copy())
        self.previous=action
        if bool(info['start']):
            self.starts.append(t)
            self.destinations.append(as_array(info['destination']).reshape(-1).astype(np.float16))
            self.moves.append(as_array(info['move']).reshape(-1).astype(np.float16))
        score=info.get('score')
        self.scores.append(float('nan') if score is None else float(as_array(score).reshape(())))
        return action

    def finish(self,args,paths,weight_hash):
        t=len(self.actions)
        self.frame(t)
        if self.starts[:1]!=[0] or len(set(self.starts))!=len(self.starts):
            raise RuntimeError('Invalid launch sequence')
        lens=np.diff([*self.starts,t])
        starts=np.zeros(t,dtype=bool);starts[self.starts]=True
        if args.kind=='anchor' or args.schedule=='fixed10':
            if self.starts!=list(range(0,t,10)):
                raise ValueError('Fixed-clock launch mismatch')
        if args.schedule=='quota40':
            for left in range(0,t-39,40):
                if starts[left:left+40].sum()!=4:
                    raise ValueError(f'Unmatched complete-window decision budget at {left}')
        stem=episode_name(self.spec)
        trace=paths/'traces'/(stem+'.npz')
        tmp=trace.with_suffix('.tmp')
        with tmp.open('wb') as out:
            np.savez_compressed(out,rgb=np.stack(self.rgb),frame_steps=self.frame_steps,state=self.states,
                                action=self.actions,chunk_start=starts,cut_steps=self.starts,
                                cut_score=np.array(self.scores,dtype='float32'),cut_logit=self.logits,threshold=self.thresholds,
                                age=self.ages,shadow_error=self.shadow_error,z=self.z,enriched=self.enriched,destination=self.destinations,
                                move=self.moves,end_state=self.obs['state'],success=self.success)
        tmp.replace(trace)
        row=dict(self.spec,model=args.model,seed=args.seed,kind=args.kind,schedule=args.schedule,
                 token=args.token,inertia=args.inertia,mask_inertia=args.mask_inertia,gpu_name=args.gpu_name,gpu_uuid=args.gpu_uuid,instruction=self.instruction,task_index=self.task_id,task_exposure=self.exposure,
                 success=self.success,steps=t,horizon=self.horizon,calls=len(self.starts),planner_calls=len(self.starts),
                 chunk_lengths=lens.tolist(),cut_steps=self.starts,action_calls=t,encoder_calls=t,
                 trace_path=str(trace.relative_to(ROOT)),start_digest=self.start_digest,weights_sha256=weight_hash,clock_seed=self.clock_seed,
                 termination='goal' if self.success else ('native_done' if self.obs['done'] else 'horizon'))
        save_json(paths/'rows'/(stem+'.json'),row)
        print(args.model,stem,'success',int(self.success),'steps',t,'plans',len(self.starts),flush=True)


@torch.inference_mode()
def run(args):
    ident=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).splitlines()[0]
    args.gpu_name,args.gpu_uuid=map(str.strip,ident.split(',',1))
    specs=[json.loads(line) for line in args.manifest.read_text().splitlines() if line]
    if len({episode_name(s) for s in specs})!=len(specs) or not specs:
        raise ValueError('Duplicate or empty cohort')
    if len({s['split'] for s in specs})!=1:
        raise ValueError('Expected a single manifest split')
    namespace={'validation':'val','test':'test','reference':'reference'}[specs[0]['split']]
    weight_hash=digest(args.weights) if args.weights else digest(Path('/workspace/aktok/tokenizer5/tok7_lang_fixed10/policy.pt'))
    if namespace=='test' and not args.lock:
        raise ValueError('Prospective choices require an evaluation lock')
    if args.lock:
        from native_lock import verify_rollout
        verify_rollout(args,weight_hash)
    path=ROOT/'native'/namespace/args.model
    for name in ('rows','traces','logs'):
        (path/name).mkdir(parents=True,exist_ok=True)
    todo=[]
    for k,spec in enumerate(specs):
        if k%args.shards!=args.shard:
            continue
        file=path/'rows'/(episode_name(spec)+'.json')
        if file.exists():
            previous=json.loads(file.read_text())
            if previous['weights_sha256']!=weight_hash or not (ROOT/previous['trace_path']).exists():
                raise ValueError('Mismatched or incomplete existing rollout')
        else:
            todo.append(spec)
    if not todo:
        return
    assets=AnchorAssets()
    controller=None
    inertia_encoder=None
    if args.inertia and not args.mask_inertia:
        from native_inertia import OnlineInertia
        inertia_encoder=OnlineInertia()
    if args.mask_inertia and not args.inertia:
        raise ValueError('Masking requires an INERTIA model condition')
    if args.kind=='learned':
        from multichunk import DestinationController
        if args.weights is None:
            raise ValueError('Expected a trained checkpoint')
        extra={'mask_inertia':True} if args.mask_inertia else {}
        controller=DestinationController(args.weights,device='cuda',schedule=args.schedule,token=args.token,**extra)
    with ExitStack() as stack:
        sims=[];agents=[]
        for i in range(min(args.parallel,len(todo))):
            port=args.port+i
            client=Sim(port=port,server=str(ROOT/'code/sim_server.py'),log=str(path/'logs'/f'server_{port}.log'))
            stack.callback(client.close);sims.append(client)
            agents.append(controller.fork() if controller is not None else None)
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=len(sims)))
        for start in range(0,len(todo),len(sims)):
            group=[Episode(s,sim,assets,p) for s,sim,p in zip(todo[start:start+len(sims)],sims,agents)]
            while True:
                live=[e for e in group if not e.done]
                if not live:
                    break
                # Singleton encoder calls preserve the archived reference's numerical path;
                # every arm gets the same observation transform regardless of batch composition.
                if args.vision_batch:
                    feats=assets.vision_batch([e.obs['img'] for e in live])
                else:
                    feats=[assets.vision_batch([e.obs['img']])[0] for e in live]
                futures=[pool.submit(e.sim.step,e.action(f,assets,args,inertia_encoder)) for e,f in zip(live,feats)]
                for e,future in zip(live,futures):
                    e.obs=future.result()
                    e.success=bool(e.obs['success'])
                    e.done=bool(e.obs['done']) or len(e.actions)>=e.horizon
                    if e.done:
                        e.finish(args,path,weight_hash)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--kind',choices=('anchor','learned'),required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--schedule',default='native')
    parser.add_argument('--token',default='normal')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--lock',type=Path)
    parser.add_argument('--parallel',type=int,default=4)
    parser.add_argument('--port',type=int,default=17200)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--frame-stride',type=int,default=8)
    parser.add_argument('--vision-batch',action='store_true')
    parser.add_argument('--inertia',action='store_true')
    parser.add_argument('--mask-inertia',action='store_true')
    parser.add_argument('--shadow-anchor',action='store_true',help='Compare same-observation commands with stock fixed planner during parity runs')
    run(parser.parse_args())
