"""Matched simulator starts, pose-controlled probes and encoder adaptation support."""
import argparse
import fcntl
import json
import re
import subprocess
import time
from pathlib import Path
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from frame_policy import ROOT, L, CUTS, FramePolicy, language, write_json
from grasp_state import Features, paired_probe
from sim_client import Sim


def backbone(source):
    path=ROOT/'encoder_v1c/encoder_v1c_step6000.pt' if source=='inertia' else None
    return Features(path).eval().cuda()


def pixels(images):
    x=torch.stack([torch.from_numpy(np.array(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC))) for im in images])
    return normalize(x)


def normalize(x):
    x=x.cuda().permute(0,3,1,2).float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]


def clean(s):
    return re.sub('[^a-z0-9 ]','',s.lower()).strip()


def learned_cut(h):
    right=h[-1]-h[-4]
    left=h[-4]-h[-7]
    return float(torch.sigmoid(((right-left).norm()/(right.norm()+left.norm()+1e-6)-.6)/.1))


@torch.inference_mode()
def evaluate(args):
    ck=torch.load(args.weights,weights_only=True)
    norm=ck['norm'];source=ck['source'];mode=ck['mode']
    if args.force=='shuffle' and 'train_cuts' not in ck:
        calibration='joint_calibration' if 'adapt' in ck else 'train_cuts'
        ck['train_cuts']=json.loads((args.weights.parent/f"{calibration}_{ck['seed']}.json").read_text())
    model=FramePolicy(len(norm['xm'])).cuda().eval()
    model.load_state_dict(ck['model'])
    vision=None if source=='direction' else backbone(source)
    if 'adapt' in ck:
        vision.load_state_dict(ck['adapt'],strict=False)
    text=language()
    ids={clean(v):int(k) for k,v in json.loads((ROOT/'tasks.json').read_text()).items()}
    if vision is not None and not args.out.with_suffix('.grasp.json').exists():
        # These paired renders have no recorded prefix. Compare a single observation with the same instruction.
        encoded=[];groups=[]
        for p in sorted([*list((ROOT/'intent_probe/pairs').glob('*.npz')),*list((ROOT/'intent_probe/pairs_extra').glob('*.npz'))]):
            suite,tid,_=p.stem.split('_')
            # Obtain task language from the task map emitted by the simulator during the original rollouts.
            names=args.task_map
            task=names.get(suite+'_'+tid)
            if task is None:
                continue
            with np.load(p) as pair:
                im=pixels([pair['held'],pair['empty']])
            jitter=F.pad(im,(1,0,1,0),mode='replicate')[:,:,:-1,:-1]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                f=vision(torch.cat([im,jitter])).float()
            h=model.encode(((f-norm['xm'])/norm['xs'])[:,None],text[[ids[clean(task)]]].expand(4,-1))
            encoded.append(h[:,0].cpu().numpy());groups.append(suite+'_'+tid)
        if len(encoded)>=4:
            arrays=np.stack(encoded,axis=1).astype('float64')
            write_json(args.out.with_suffix('.grasp.json'),dict(n=len(groups),groups=len(set(groups)),scores=paired_probe(*arrays,groups)))
    if args.probe_only:return
    rows=json.loads(args.out.read_text()) if args.out.exists() else []
    done={(r['suite'],r['task'],r['init']) for r in rows}
    cohort=[(suite,t,i) for i in range(2) for suite,tasks in [('spatial',[0]),('object',[0]),('goal',[0]),('10',[0,2,4,6,8])] for t in tasks]
    todo=[k for k in cohort if k not in done]
    if not todo:return
    with ExitStack() as stack:
        sims=[]
        for j in range(args.parallel):
            sim=Sim(port=args.port+j,log=f'/workspace/sim/server_{args.port+j}.log')
            stack.callback(sim.close);sims.append(sim)
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=len(sims)))
        for k in range(0,len(todo),len(sims)):
            group=todo[k:k+len(sims)]
            states=[]
            for sim,(suite,task,init) in zip(sims,group):
                r=sim.reset(suite,task,init)
                states.append(dict(r=r,sim=sim,lang=text[ids[clean(r['task'])]],limit=r['max_steps'],
                                   smooth=None,prev=None,done=False,hist=[],calls=0,cuts=[],survival=1.,active=False,
                                   rng=np.random.default_rng(31+init*100+task)))
            for t in range(max(s['limit'] for s in states)):
                live=[s for s in states if not s['done']]
                if not live:break
                if vision is None:
                    feats=[]
                    for s in live:
                        pos=s['r']['state'][:3]
                        delta=np.zeros(3) if s['prev'] is None else pos-s['prev']
                        feats.append(delta/max(1e-8,np.linalg.norm(delta)));s['prev']=pos
                    feats=torch.as_tensor(np.stack(feats),device='cuda',dtype=torch.float32)
                else:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        feats=vision(pixels([s['r']['img'] for s in live])).float()
                phase=t%L
                for s,f in zip(live,feats):
                    if source=='smooth' and s['smooth'] is not None:f=.25*f+.75*s['smooth']
                    s['smooth']=f
                    if phase==0:
                        s['hist']=[];s['survival']=1.;s['active']=False
                        if args.force=='shuffle' or mode=='shuffle':
                            s['scheduled']=int(s['rng'].choice(ck['train_cuts']))
                    s['hist'].append((f-norm['xm'])/norm['xs'])
                h=model.encode(torch.stack([torch.stack(s['hist']) for s in live]),torch.stack([s['lang'] for s in live]))
                pending=[]
                for s,z in zip(live,h):
                    if mode=='frame':
                        action=model.head(z[-1])
                    else:
                        if phase==0:
                            s['dest']=z[0]+model.plan(z[0]);s['calls']+=1
                        cut=False
                        if phase in CUTS and not s['active']:
                            if args.force=='midpoint' or mode=='fixed':cut=phase==16
                            elif args.force=='shuffle' or mode=='shuffle':cut=phase==s['scheduled']
                            else:
                                s['survival']*=1-learned_cut(z)
                                cut=s['survival']<=.5 or phase==26
                        if cut:
                            cur=z[-1]
                            prior=model.token(torch.cat([z[:-1].mean(0),z[-2]-z[0],z.new_tensor([phase/L])]))
                            kv=torch.stack([prior,cur])[None]
                            mix=model.context(cur[None,None],kv,kv,need_weights=False)[0][0,0]
                            s['dest']=cur+model.plan(cur+mix);s['calls']+=1;s['cuts'].append(phase);s['active']=True
                        action=model.head(z[-1]+model.feedback(s['dest']-z[-1]))
                    act=(action*norm['ast']+norm['am']).cpu().numpy().clip(-1,1)
                    act[6]=1 if act[6]>0 else -1
                    pending.append(pool.submit(s['sim'].step,act))
                for s,step_result in zip(live,pending):
                    s['r']=step_result.result();s['steps']=t+1
                    s['done']=s['r']['done'] or t+1>=s['limit']
            for (suite,task,init),s in zip(group,states):
                rows.append(dict(suite=suite,task=task,init=init,success=bool(s['r']['success']),steps=s['steps'],
                                 calls=s['calls'],cuts=s['cuts']))
            write_json(args.out,rows)
            print(args.out.name,len(rows),'successes',sum(r['success'] for r in rows),flush=True)


@contextmanager
def worker_slot(directory):
    """Cap simultaneous encoder/EGL groups on the study's single 4090."""
    directory.mkdir(exist_ok=True)
    while True:
        for i in range(4):
            with (directory/f'worker-{i}').open('a') as handle:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                free=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
                if int(free.splitlines()[0])<5200:break
                yield
                return
        time.sleep(7)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--port',type=int,default=6410);p.add_argument('--parallel',type=int,default=4)
    p.add_argument('--force',choices=['midpoint','shuffle'])
    p.add_argument('--task-map',type=Path,required=True)
    p.add_argument('--probe-only',action='store_true')
    args=p.parse_args();slots=args.task_map.parent/'worker_slots';args.task_map=json.loads(args.task_map.read_text())
    # Allow idle workers to pick up later seeds without racing an existing writer.
    with args.out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        saved=json.loads(args.out.read_text()) if args.out.exists() else []
        if len(saved)<16 or args.probe_only:
            with worker_slot(slots):
                evaluate(args)
