"""Evaluate clean and disturbed continuations and endpoint-preserving action permutations."""
import argparse,fcntl,hashlib,json,os,sys,time
from collections import deque
from pathlib import Path
import numpy as np
import torch
BASE=Path('/workspace/aktok/dec29_path_actor')
sys.path.insert(0,str(BASE/'code'))
from study import PathActor,K,H,words,image,frozen,sha,dump
from straight_runtime import VisualStream
from sim_client import Sim
from native_anchor import AnchorAssets
R=BASE/'transfer'
def perturb(case):
    h=hashlib.sha256(f"transfer-path-v1/{case['suite']}/{case['task']}/{case['init']}".encode()).digest()
    return (34,54)[h[0]%2],h[1]%2,(-.8,.8)[h[2]%2]
def pad(q,n):
    return torch.stack([q[0]]*(n-len(q))+list(q),1)
def cycle(n,mode):
    p=np.arange(K);inner=p[1:n-1].copy()
    p[1:n-1]=inner[::-1] if mode=='order_reverse' else np.roll(inner,len(inner)//2)
    return p
def contents(spec):
    weights={};parents={}
    for seed in spec['seeds']:
        parents[seed]=frozen(seed)
        for regime in ('full','quarter','half'):
            rr=BASE if regime=='full' else R/'regimes'/regime
            batches=set()
            for mode in spec['methods']:
                name=f'{mode}_{seed}';p=rr/'models'/(name+'.pt');rec=json.loads(p.with_suffix('.json').read_text())
                value=sha(p);assert value==rec['sha256'] and (regime!='full' or value==spec['full_weights'][name])
                assert rec['parent']==spec['parent_weights'][f'predictive_{seed}.pt'] and rec['registration']==sha(rr/'protocol.json')
                assert rec['windows']==36000 and rec['validation'][str(rec['selected'])]['episodes']==spec['source_counts'][regime]['validation']
                batches.add(rec['minibatches']);weights[f'{regime}_{name}']=value
            assert len(batches)==1
    return weights,parents
def locked(spec,weights):
    body=dict(registration=sha(R/'protocol.json'),models=weights,original_sources=spec['parent_weights'],new_language=sha(R/'new_language.npz'),
        runtime={str(p.relative_to(BASE)):sha(p) for p in [R/'code/native.py',R/'code/components_server.py',R/'code/fit_subset.py',*[BASE/'code'/name for name in ('study.py','sim_client.py','sim_server.py','policy.py','straight_model.py','straight_runtime.py','native_anchor.py')]]},
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),fit={r:sha(R/'regimes'/r/'fit.complete') for r in ('quarter','half')})
    assert body['new_language']==spec['clipped_text']
    with (R/'logs/lock.mutex').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if (R/'lock.json').exists():assert json.loads((R/'lock.json').read_text())==body
        else:dump(R/'lock.json',body)
    return sha(R/'lock.json')
@torch.inference_mode()
def trial(sim,assets,encoder,projection,language,newlang,newwords,case,actor,net,th,regime,mode,seed,stress,seal,port):
    obs=sim.fresh_reset(case['suite'],case['task'],case['init']);phys=sim.fingerprint();clean=assets._clean
    assert clean(obs['task'])==clean(case['instruction'])
    if case['suite']=='90':gid=next(i for i,v in enumerate(newwords) if v['task']==case['task']);goal=newlang[gid:gid+1]
    else:
        gid=assets.task_id(obs['task']);assert gid==case['data_id'];goal=language[gid:gid+1]
    startcam=hashlib.sha256(obs['img'].tobytes()+obs['state'].tobytes()).hexdigest();horizon=int(obs['max_steps'])
    onset,axis,override=perturb(case);prev=torch.zeros(1,7,device='cuda');sensors=deque(maxlen=3);mixed=deque(maxlen=H)
    calls=[];vq=[];acts=[];applied=[];theta=[];logit=[];tokens=[];plans=[];rawplans=[];maps=[];rgb=[];ticks=[];ms=[];fbrows=[]
    for t in range(horizon):
        im=obs['img'];q=torch.tensor(obs['state'],device='cuda')[None];z=encoder(projection.from_raw(assets.vision_batch([im]))).half().float()[:,None]
        if mode=='prior':m=actor.observe(z,q[:,None],prev[:,None],goal)[:,0].float()
        else:
            sensors.append(net.observe(z,None,q[:,None],prev[:,None],goal,actor)[:,0]);m=net.mixed(pad(sensors,3))[:,-1]
        mixed.append(m);h=pad(mixed,H);phase=t%20
        if phase==0:fired=False
        if mode=='prior':score=turn=0.
        else:
            g,v=net.score(h);score=float(g[0,-1]);turn=float(v[0,-1])
        second=phase==10 if mode in ('fixed','prior') else (not fired and 6<=phase<=14 and (phase==14 or score>=th))
        if phase==0 or second:
            if second:fired=True
            calls.append(t);launch=t;initial=m
            if mode=='prior':
                with torch.autocast('cuda',dtype=torch.bfloat16):p,_,_=actor.plan(h)
                p=p.float();tok=p.flatten(-2)
            else:tok=net.issue(h,actor);p=net.decode(tok)
            ix=cycle(20-phase,mode) if second and mode.startswith('order_') else np.arange(K)
            updated=p[:,ix];tokens.append(tok[0].cpu().numpy());rawplans.append(p[0].cpu().numpy());plans.append(updated[0].cpu().numpy());maps.append(ix.astype(np.uint8))
        age=t-launch;fb=torch.zeros(1,7,device='cuda') if mode=='prior' else net.correction(tok,m-initial,m.new_full((1,1),age))
        u=actor.native(updated[:,age]+fb)[0].cpu().numpy();actual=u.copy()
        if stress=='pulse' and onset<=t<onset+6:actual[axis]=override
        acts.append(u);applied.append(actual);vq.append(obs['state']);theta.append(turn);logit.append(score);ms.append(m[0].float().cpu().numpy());fbrows.append(fb[0].cpu().numpy())
        if t%16==0:ticks.append(t);rgb.append(im[::2,::2].copy())
        obs=sim.step(actual);prev=torch.tensor(actual[None],device='cuda')
        if obs['success']:break
    ticks.append(t+1);rgb.append(obs['img'][::2,::2].copy())
    sim._send(dict(cmd='finished_components'));clauses=sim._recv()
    assert len(clauses['history'])==t+2
    tag=f"{case['suite']}_{case['task']}_{case['init']}_{seed}_{stress}_{regime}_{mode}";p=R/'test'/(tag+'.npz');tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,suite=case['suite'],task=case['task'],init=case['init'],family=case['family'],instruction=case['instruction'],seed=seed,stress=stress,regime=regime,mode=mode,
        goal_clauses=json.dumps(clauses['labels']),goal_history=np.asarray(clauses['history'],dtype=bool),
        onset=onset,axis=axis,override=override,success=bool(obs['success']),steps=t+1,horizon=horizon,start=phys,camera=startcam,port=port,lock=seal,
        q=vq,action=acts,applied=applied,mixed=ms,turn=theta,score=logit,threshold=th,calls=calls,token=tokens,plan=plans,fresh_plan=rawplans,permutation=maps,feedback=fbrows,frames=ticks,rgb=rgb)
    tmp.replace(p);dump(R/'receipts'/(tag+'.json'),dict(file=p.name,bytes=p.stat().st_size,sha256=sha(p)))
def execute(lane):
    while not all(p.exists() for p in [R/'regimes/half/fit.complete',Path('/workspace/dec28/sim_ready'),Path('/workspace/dec28/vision_ready')]):time.sleep(6)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    spec=json.loads((R/'protocol.json').read_text());weights,actors=contents(spec);seal=locked(spec,weights);nets={};thresholds={}
    for regime in ('quarter','half','full'):
        root=BASE if regime=='full' else R/'regimes'/regime
        for k in spec['seeds']:
            for mode in spec['methods']:
                ck=torch.load(root/'models'/f'{mode}_{k}.pt',weights_only=True);st=ck['state'];m=PathActor(mode,st['basis'],st['mean']).cuda().eval()
                m.load_state_dict(st);nets[regime,k,mode]=m;thresholds[regime,k,mode]=ck['threshold']
    cam=AnchorAssets();enc=image();proj=VisualStream(None,BASE/'inputs/projections.npz','cuda');lang=words();newwords=json.loads((R/'new_words.json').read_text())
    with np.load(R/'new_language.npz') as d:external=torch.tensor((d['tokens']*d['mask'][...,None]).sum(1)/d['mask'].sum(1)[:,None],dtype=torch.float32,device='cuda')
    # Order is specified before scoring; each physical scene and all its interventions stay on one worker and lane.
    cases=[dict(c,init=i) for i in spec['inits'] for c in spec['cohort']]
    port=22380+lane;sim=Sim(port=port,server=str(R/'code/components_server.py'),log=str(R/'logs'/f'sim{lane}.log'))
    try:
        for i,case in enumerate(cases):
            ct=f"{case['suite']}_{case['task']}_{case['init']}"
            with (R/'logs'/(ct+'.mutex')).open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                for seed in spec['seeds']:
                    for stress in spec['stress']:
                        choices=[('quarter',x) for x in spec['methods']]+[('half',x) for x in spec['methods']]+[('full',x) for x in spec['methods']]+[('parent','prior')]
                        if case['order']:choices.extend([('full',x) for x in spec['interventions']])
                        for regime,mode in choices:
                            tag=f'{ct}_{seed}_{stress}_{regime}_{mode}'
                            if (R/'receipts'/(tag+'.json')).exists():continue
                            k='geometry' if mode.startswith('order_') else mode
                            trial(sim,cam,enc,proj,lang,external,newwords,case,actors[seed],nets.get((regime,seed,k)),thresholds.get((regime,seed,k),0.),regime,mode,seed,stress,seal,port)
                print('complete',ct,'port',port,flush=True)
    finally:sim.close()
    (R/'logs'/f'lane{lane}.complete').write_text('scanned registered cohort\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',type=int);execute(p.parse_args().lane)
