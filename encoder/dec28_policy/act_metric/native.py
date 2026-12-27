"""All timing priors are removed. Every contender uses one identical ACT fixed-ten wrapper."""
import argparse,fcntl,hashlib,json,time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from metric import ROOT,BASE,ARMS,words,sha,atomic
from policy import Actor,H
from straight_runtime import VisualStream
from native_anchor import AnchorAssets
from sim_client import Sim

def lock_and_load(reg):
    models={};fitted={};valid={}
    for seed in reg['seeds']:
        batches=set()
        for arm in reg['arms']:
            key=f'{arm}_{seed}'
            if arm=='prior':
                path=BASE/'models'/f'predictive_{seed}.pt';expected=reg['inputs'][f'models/predictive_{seed}.pt']
            else:
                path=ROOT/'models'/(key+'.pt');receipt=json.loads(path.with_suffix('.json').read_text())
                expected=receipt['sha256'];batches.add(receipt['batches_sha256'])
                if receipt['registration']!=sha(ROOT/'protocol.json') or receipt['source_windows']!=72000:raise ValueError('Changed training protocol')
            if sha(path)!=expected:raise ValueError('Wrong native motor')
            ck=torch.load(path,weights_only=True);actor=Actor().cuda().eval();actor.load_state_dict(ck if arm=='prior' else ck['actor'])
            valid[key]=actor;fitted[key]=expected
        if len(batches)!=1:raise ValueError('Training batches differ across source geometry')
    srcdir=BASE/'basecode';source=[srcdir/n for n in ('policy.py','straight_runtime.py','straight_model.py','sim_server.py','sim_client.py')]
    source.extend([ROOT/'code'/n for n in ('native.py','metric.py','train.py')]);source.append(Path('/workspace/aktok/multichunk/code/native_anchor.py'))
    spec=dict(protocol=sha(ROOT/'protocol.json'),motor=fitted,source={p.name:sha(p) for p in source},deployment='fixed10, DINO -> predictive; no v1c and no timing module',fit_marker=sha(ROOT/'fit.complete'))
    target=ROOT/'lock.json'
    with (ROOT/'logs/lock.mutex').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if target.exists():
            if json.loads(target.read_text())!=spec:raise ValueError('Native lock changed')
        else:atomic(target,spec)
    return valid,fitted,sha(target)

@torch.inference_mode()
def trial(sim,cam,visual,actor,text,case,tag,weight,lock,port,out):
    obs=sim.fresh_reset(case['suite'],case['task'],case['init']);physics=sim.fingerprint()
    code=cam.task_id(obs['task']);goal=text[code:code+1];instruction=obs['task'];horizon=int(obs['max_steps'])
    image_hash=hashlib.sha256(obs['img'].tobytes()+obs['state'].tobytes()).hexdigest()
    hist=deque(maxlen=H);prev=torch.zeros(1,7,device='cuda');qlog=[];actions=[];calls=[];frames=[];rgb=[]
    for t in range(horizon):
        im=obs['img'];q=torch.tensor(obs['state'],device='cuda')[None]
        cell=visual.from_raw(cam.vision_batch([im])).half().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            hist.append(actor.observe(cell[:,None],q[:,None],prev[:,None],goal)[:,0].float())
            if t%10==0:
                seq,_,_=actor.plan(torch.stack([hist[0]]*(H-len(hist))+list(hist),1))
        if t%10==0:
            plan=actor.native(seq.float())[0];calls.append(t)
        action=plan[t%10].cpu().numpy();actions.append(action);qlog.append(obs['state'])
        if t%16==0:frames.append(t);rgb.append(im[::2,::2].copy())
        prev=torch.tensor(action[None],device='cuda');obs=sim.step(action)
        if obs['success']:break
    frames.append(t+1);rgb.append(obs['img'][::2,::2].copy())
    tmp=out.with_suffix('.part')
    with tmp.open('wb') as stream:np.savez_compressed(stream,**case,condition=tag,weight=weight,lock=lock,port=port,
        success=bool(obs['success']),steps=t+1,horizon=horizon,calls=calls,actions=actions,q=qlog,frames=frames,rgb=rgb,physics=physics,camera=image_hash,instruction=instruction)
    tmp.replace(out)

def execute(lane):
    while not (ROOT/'fit.complete').exists():time.sleep(15)
    while lane and not (ROOT.parent/'continuous/gradient_native.complete').exists() and not (ROOT/'native.complete').exists():time.sleep(15)
    if (ROOT/'native.complete').exists():return
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');reg=json.loads((ROOT/'protocol.json').read_text());nets,weights,seal=lock_and_load(reg)
    cam=AnchorAssets();visual=VisualStream(BASE/'encoders/predictive.pt',BASE/'data/projections.npz','cuda');text=words(BASE/'data/text_clip.npz')
    port=22310+lane;sim=Sim(port=port,server=str(BASE/'basecode/sim_server.py'),log=str(ROOT/'logs'/f'sim_{lane}.log'))
    cases=reg['cases'];order=sorted(range(len(cases)),key=lambda i:(i%2!=lane,i))
    try:
        while not (ROOT/'native.complete').exists():
            for idx in order:
                row=cases[idx];tag=f"{row['suite']}_{row['task']}_{row['init']}"
                with (ROOT/'logs'/f'{tag}.mutex').open('a') as fd:
                    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    target=ROOT/'test'
                    for seed in reg['seeds']:
                        for aa in reg['arms']:
                            arm=f'{aa}_{seed}';path=target/f'{tag}_{arm}.npz'
                            if not path.exists():trial(sim,cam,visual,nets[arm],text,row,arm,weights[arm],seal,port,path)
                print('case complete',lane,tag,flush=True)
            count=len(list((ROOT/'test').glob('*.npz')))
            if count==reg['native']:(ROOT/'native.complete').write_text('400 native ACT endpoints\n')
            elif count>reg['native']:raise ValueError('Unexpected native trial')
            else:time.sleep(10)
    finally:sim.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',type=int,choices=(0,1));execute(p.parse_args().lane)
