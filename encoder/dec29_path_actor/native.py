"""Apply causal live cuts and decode an ordered token with current-state feedback."""
import argparse,fcntl,hashlib,json,time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from study import ROOT,PathActor,H,K,sha,dump,words,image,frozen
from straight_runtime import VisualStream
from sim_client import Sim
from native_anchor import AnchorAssets

def lock(spec):
    tag={}
    scripts={j:sha(ROOT/'code'/j) for j in ('native.py','study.py','policy.py','sim_server.py','sim_client.py','straight_runtime.py','straight_model.py','fit.py')}
    scripts['native_anchor.py']=sha(Path('/workspace/aktok/multichunk/code/native_anchor.py'))
    for seed in spec['seeds']:
        digests={}
        for mode in ('geometry','direct','fixed'):
            p=ROOT/'models'/f'{mode}_{seed}.pt';r=json.loads(p.with_suffix('.json').read_text())
            assert sha(p)==r['sha256'] and r['parent']==spec['inputs'][f'predictive_{seed}.pt'] and r['registration']==sha(ROOT/'protocol.json')
            tag[f'{mode}_{seed}']=r['sha256'];digests[mode]=r['minibatches']
        if len(set(digests.values()))!=1:raise ValueError('Source minibatches differed')
    value=dict(models=tag,scripts=scripts,registration=sha(ROOT/'protocol.json'),inputs=spec['inputs'],
               software=dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name()))
    path=ROOT/'lock.json'
    with (ROOT/'logs'/'seal.mutex').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Native lock changed')
        if not path.exists():dump(path,value)
    return sha(path)

def pad(history,n):
    return torch.stack([history[0]]*(n-len(history))+list(history),1)
def finger(a):
    return torch.where(a[...,-1:]>0,1.,-1.)
@torch.inference_mode()
def trial(sim,assets,projection,vision,text,a,net,mode,threshold,case,seed,seal,port):
    obs=sim.fresh_reset(case['suite'],case['task'],case['init']);start=sim.fingerprint()
    cam=hashlib.sha256(obs['img'].tobytes()+obs['state'].tobytes()).hexdigest()
    instruction=obs['task'];goal=text[assets.task_id(instruction):assets.task_id(instruction)+1];horizon=int(obs['max_steps'])
    sensors=deque(maxlen=3);mixed=deque(maxlen=H);previous=torch.zeros(1,7,device='cuda')
    calls=[];features=[];issued=[];qrows=[];cmds=[];raw_turn=[];logits=[];frames=[];rgb=[];all_feedback=[];genuine=[]
    for t in range(horizon):
        q=torch.tensor(obs['state'],device='cuda')[None];im=obs['img']
        z=vision(projection.from_raw(assets.vision_batch([im]))).half().float()[:,None]
        if mode=='prior':
            current=a.observe(z,q[:,None],previous[:,None],goal)[:,0].float()
        else:
            s=net.observe(z,None,q[:,None],previous[:,None],goal,a)[:,0]
            sensors.append(s);current=net.mixed(pad(sensors,3))[:,-1]
        mixed.append(current);h=pad(mixed,H);phase=t%20
        if mode=='prior':
            score=turn=0.
        else:
            l,theta=net.score(h);score=float(l[0,-1]);turn=float(theta[0,-1])
        if phase==0:fired=False
        learn=mode in ('geometry','direct','geometry_previous','geometry_zero')
        second=(6<=phase<=14 and not fired and (phase==14 or score>=threshold)) if learn else phase==10
        if phase==0 or second:
            if second:fired=True
            launch=t;calls.append(t);start_m=current
            if mode=='prior':
                with torch.autocast('cuda',dtype=torch.bfloat16):p,_,_=a.plan(h)
                seq=p.float();fresh_token=p.float().flatten(-2);tok=fresh_token
            else:
                fresh_token=net.issue(h,a)
                if second and mode=='geometry_previous':tok=tok.clone()
                elif second and mode=='geometry_zero':tok=torch.zeros_like(fresh_token)
                else:tok=fresh_token
                seq=net.decode(tok)
            genuine.append(fresh_token[0].cpu().numpy());issued.append(tok[0].cpu().numpy())
        age=t-launch;fb=torch.zeros(1,7,device='cuda') if mode=='prior' else net.correction(tok,current-start_m,current.new_full((1,1),age))
        u=a.native(seq[:,age]+fb)[0].cpu().numpy()
        qrows.append(obs['state']);cmds.append(u);features.append(current[0].float().cpu().numpy());raw_turn.append(turn);logits.append(score);all_feedback.append(fb[0].cpu().numpy())
        if t%12==0:frames.append(t);rgb.append(im[::2,::2].copy())
        obs=sim.step(u);previous=torch.tensor(u[None],device='cuda')
        if obs['success']:break
    frames.append(t+1);rgb.append(obs['img'][::2,::2].copy())
    name=f"{case['suite']}_{case['task']}_{case['init']}_{seed}_{mode}";path=ROOT/'outbox'/(name+'.npz');tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**case,seed=seed,mode=mode,lock=seal,port=port,start=start,camera=cam,steps=t+1,
        success=bool(obs['success']),horizon=horizon,instruction=instruction,calls=calls,action=cmds,q=qrows,turn=raw_turn,threshold=threshold,score=logits,
        mixed=features,feedback=all_feedback,token=issued,fresh=genuine,frames=frames,rgb=rgb)
    tmp.replace(path);dump(ROOT/'rows'/(name+'.json'),dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size))

def main(lane):
    while not (ROOT/'fit.complete').exists():time.sleep(8)
    spec=json.loads((ROOT/'protocol.json').read_text());torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    seal=lock(spec);asset=AnchorAssets();proj=VisualStream(None,ROOT/'inputs/projections.npz','cuda')
    vis=image();text=words();actors={};models={};thresholds={}
    for seed in spec['seeds']:
        actors[seed]=frozen(seed)
        for mode in ('geometry','direct','fixed'):
            ck=torch.load(ROOT/'models'/f'{mode}_{seed}.pt',weights_only=True);net=PathActor(mode,ck['state']['basis'],ck['state']['mean']).cuda().eval()
            net.load_state_dict(ck['state']);models[seed,mode]=net;thresholds[seed,mode]=ck['threshold']
    port=22370+lane;sim=Sim(port=port,server=str(ROOT/'code/sim_server.py'),log=str(ROOT/'logs'/f'sim{lane}.log'))
    try:
        for ix,case in enumerate(spec['cases']):
            if ix%2!=lane:continue
            for seed in spec['seeds']:
                for mode in spec['methods']:
                    name=f"{case['suite']}_{case['task']}_{case['init']}_{seed}_{mode}"
                    if (ROOT/'rows'/(name+'.json')).exists():continue
                    while len(list((ROOT/'outbox').glob('*.npz')))>=16:time.sleep(3)
                    kind=mode.split('_')[0]
                    trial(sim,asset,proj,vis,text,actors[seed],models.get((seed,kind)),mode,thresholds.get((seed,kind),0.),case,seed,seal,port)
            print('complete',lane,case,flush=True)
    finally:sim.close()
    (ROOT/f'lane{lane}.complete').write_text('252 sealed trials\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',type=int,choices=(0,1));main(p.parse_args().lane)
