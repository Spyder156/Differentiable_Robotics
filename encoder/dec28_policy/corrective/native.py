"""Run preregistered singleton ACT controls in actual LIBERO with a bounded HDD outbox."""
import hashlib,json,time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from control import ROOT,Feedback,native,parent,save_json,sha
from train import lang
from straight_runtime import VisualStream
from sim_client import Sim
from native_anchor import AnchorAssets

def force(suite,task,init):
    h=hashlib.sha256(f'corrective-v1/{suite}/{task}/{init}'.encode()).digest()
    return (34,54)[h[0]%2],h[1]%2,(-.8,.8)[h[2]%2]
def freeze():
    reg=json.loads((ROOT/'data/registration.json').read_text())
    required={}
    for s in reg['seeds']:
        for mode in ('direct','innovation'):
            p=ROOT/'models'/f'{mode}_{s}.pt';r=json.loads(p.with_suffix('.json').read_text())
            if r['weight']!=sha(p) or r['registration']!=sha(ROOT/'data/registration.json'):raise ValueError('Changed feedback fit')
            required[p.name]=sha(p)
    spec=dict(registration=sha(ROOT/'data/registration.json'),actor=reg['parent'],feedback=required,
              runtime={p.name:sha(p) for p in (ROOT/'code').glob('*.py')},new_language=sha(ROOT/'data/new_language.npz'))
    lock=ROOT/'lock.json'
    if lock.exists() and spec!=json.loads(lock.read_text()):raise ValueError('Changed native study')
    save_json(lock,spec);return sha(lock)

@torch.inference_mode()
def trial(sim,vision,projection,base,head,tasklang,case,newlang,reg,mode,seed,stress,lock):
    suite,task,init=case;obs=sim.fresh_reset(*case);native_hash=sim.fingerprint();initial=hashlib.sha256(obs['img'].tobytes()+obs['state'].tobytes()).hexdigest()
    text=obs['task'];limit=obs['max_steps']
    if suite=='90':
        index=next(i for i,r in enumerate(reg['new_instructions']) if r['task']==task)
        if vision._clean(text)!=vision._clean(reg['new_instructions'][index]['instruction']):raise ValueError('New language mismatch')
        goal=newlang[index:index+1]
    else:goal=tasklang[vision.task_id(text):vision.task_id(text)+1]
    previous=torch.zeros(1,7,device='cuda');recent=deque(maxlen=6);calls=[];fb=[]
    states=[];commands=[];applied=[];forecastq=[];errors=[];frames=[];rgb=[];age_list=[]
    onset,axis,override=force(*case)
    for t in range(limit):
        im=obs['img'];q=torch.tensor(obs['state'],device='cuda')[None];qm=(q-base.actor.qm)/base.actor.qs
        cells=base.image(projection.from_raw(vision.vision_batch([im]))).half().float()
        v=head.project(cells)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            encoded=base.actor.observe(cells[:,None],q[:,None],previous[:,None],goal)[:,0].float();recent.append(encoded)
        if t%10==0 or mode=='fresh':
            h=[recent[0]]*(6-len(recent))+list(recent)
            with torch.autocast('cuda',dtype=torch.bfloat16):p,pose,_=base.actor.plan(torch.stack(h,1))
            plans=p.float()*base.actor.astd+base.actor.am;ap=native(plans)
            launch=t;v0=v;q0=qm;future=q0[:,None]+pose.float();calls.append(t)
        age=t-launch;now=plans[:,age];expected=future[:,age]
        mean=ap[:,:max(age,1)].mean(1)
        ctx=head.common(v0,q0,expected,ap[:,age],mean,torch.tensor([age],device='cuda'))
        predv=head.forecast(ctx) if age else v0
        if mode in ('direct','innovation','zero') and age:
            now=now+head(ctx,predv,expected,v,qm,mode)*base.actor.astd.clamp_min(.03);fb.append(t)
        action=native(now)[0].cpu().numpy();u=action.copy()
        if stress and onset<=t<onset+6:u[axis]=override
        states.append(q[0].cpu().numpy());forecastq.append((expected*base.actor.qs+base.actor.qm)[0].cpu().numpy())
        errors.append([float((v-predv).square().mean().sqrt()),float((qm-expected).square().mean().sqrt())])
        commands.append(action);applied.append(u);age_list.append(age);previous=torch.tensor(u[None],device='cuda')
        if t%12==0:frames.append(t);rgb.append(im[::2,::2].copy())
        obs=sim.step(u)
        if bool(obs['success']) or t+1==limit:break
    frames.append(t+1);rgb.append(obs['img'][::2,::2].copy())
    name=f'{suite}_{task}_{init}_{seed}_{mode}_{int(stress)}';p=ROOT/'outbox'/(name+'.npz');tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,suite=suite,task=task,init=init,fit_seed=seed,mode=mode,stress=stress,
        instruction=text,start=native_hash,camera=initial,steps=t+1,success=bool(obs['success']),lock=lock,onset=onset,axis=axis,override=override,
        calls=calls,feedback=fb,age=age_list,q=states,predicted_q=forecastq,innovation=errors,proposed=commands,applied=applied,frames=frames,rgb=rgb)
    tmp.replace(p);save_json(ROOT/'rows'/(name+'.json'),dict(filename=p.name,sha256=sha(p),bytes=p.stat().st_size))

def run():
    torch.set_float32_matmul_precision('highest');lock=freeze();reg=json.loads((ROOT/'data/registration.json').read_text())
    vision=AnchorAssets();proj=VisualStream(None,ROOT/'data/projections.npz','cuda')
    tasklang=lang(ROOT/'data/text_clip.npz');newlang=lang(ROOT/'data/new_language.npz')
    sim=Sim(port=22020,server=str(ROOT/'code/sim_server.py'),log=str(ROOT/'logs/sim.log'))
    try:
        for seed in reg['seeds']:
            base=parent(ROOT,seed);heads={}
            for mode in ('innovation','direct'):
                model=Feedback().cuda().eval();model.load_state_dict(torch.load(ROOT/'models'/f'{mode}_{seed}.pt',weights_only=True));heads[mode]=model
            for case in reg['cases']:
                for stress in (False,True):
                    for mode in reg['arms']:
                        name=f'{case[0]}_{case[1]}_{case[2]}_{seed}_{mode}_{int(stress)}'
                        if (ROOT/'rows'/(name+'.json')).is_file():continue
                        while len(list((ROOT/'outbox').glob('*.npz')))>=6:time.sleep(2)
                        trial(sim,vision,proj,base,heads['direct' if mode=='direct' else 'innovation'],tasklang,case,newlang,reg,mode,seed,stress,lock)
                print('Finished registered start',case,seed,flush=True)
    finally:sim.close()
if __name__=='__main__':run()
