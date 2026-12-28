"""Execute the complete registered pixel experiment with the frozen causal action issuer."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from joint import Tail,features,final_block
from native import Online,Vision
from protocol import sha,save
from sim_client import Sim
from study import HISTORY,TOTAL,HIGH,LOW,Policy

# Use full FP32 arithmetic for the recurrent motor. The camera explicitly enters BF16.
# On the same pixel features cuDNN defaults can choose different TensorFloat kernels
# for a one-tick GRU and a saved batched trajectory.
torch.backends.cudnn.allow_tf32=False

def feature_digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

class Camera:
    def __init__(self,root,tasks):
        self.net=features(root)
        self.tail=Tail(self.net)
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        self.initial={k:v.detach().cpu().clone() for k,v in self.tail.state_dict().items()}
        self.prefix_mode=False
        self.phase=None
        def round_input(module,args):
            if self.prefix_mode:
                self.hidden=args[0].detach().half()
                raise PrefixReady()
        self.hook=final_block(self.net).register_forward_pre_hook(round_input)
        with np.load(root/'text_clip.npz') as f:
            words=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.text=torch.from_numpy(words).float().cuda()
        self.ids={Vision.clean(s):int(i) for i,s in json.loads(tasks.read_text()).items()}

    def __call__(self,images):
        rgb=[np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) if im.shape[:2]!=(224,224) else im for im in images]
        n=len(rgb);rgb.extend([rgb[-1]]*(8-n))
        pixels=torch.from_numpy(np.stack(rgb)).cuda().permute(0,3,1,2).float()/255
        self.prefix_mode=True
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):self.net((pixels-self.mean)/self.std)
            raise RuntimeError('Missing camera prefix')
        except PrefixReady:pass
        finally:self.prefix_mode=False
        return self.from_hidden(self.hidden[:n],8 if self.phase=='frozen' else 112)

    def from_hidden(self,h,batch):
        # Joint training used 4 windows ×28 independent images per tail call. BF16 GEMM
        # kernels change with batch shape and can move a threshold across a whole tick.
        chunks=[]
        for i in range(0,len(h),batch):
            v=h[i:i+batch];pad=torch.cat([v,v[-1:].expand(batch-len(v),-1,-1)])
            chunks.append(self.tail(pad)[:len(v)].half().float())
        return torch.cat(chunks)

    def attach(self,root,name):
        ck=torch.load(root/'models'/(name+'.pt'),map_location='cuda',weights_only=True)
        self.phase=name.split('_')[0]
        self.tail.load_state_dict(self.initial if ck['camera'] is None else ck['camera'])
        st=ck['motor'];motor=Policy({k:st[k] for k in ('zm','zs','qm','qs','am','ast')},self.text.shape[-1]).cuda().eval()
        motor.load_state_dict(st)
        return motor

class PrefixReady(Exception):
    """Stop the frozen trunk precisely at the retained penultimate activation."""

def windows(root):
    cases=[]
    for split,number in ((0,3),(2,2)):
        for task in range(40):
            p=root/'cache'/f'task_{task}.npz'
            with np.load(p) as f:indices=f['index']
            found=np.flatnonzero(indices[:,0]==split)
            if not len(found):continue
            i=int(found[0]);cases.append((task,i))
            if sum(1 for t,_ in cases if t==task)!=1:raise ValueError(task)
            number-=1
            if number==0:break
        if number:raise RuntimeError('Missing calibration windows')
    return cases

def offline(net,z,q,prev,word,kind):
    score,d,token,h=net.observe(z[None],q[None],prev[None],word[None])
    _,cut=net.distribution(score,d,kind)
    pred=net.trajectories(token,h,cut[:,None])[0,0]
    return int(cut[0]),pred

def audit(root,simroot,name,cam,net):
    result=[]
    for task,i in windows(root):
        with np.load(root/'shards'/f'task_{task}.npz') as a:
            images=a['rgb'][i];q=torch.from_numpy(a['q'][i].astype('float32')).cuda();prev=torch.from_numpy(a['prev'][i].astype('float32')).cuda();ix=a['index'][i]
        z=torch.cat([cam(images[j:j+8]) for j in range(0,len(images),8)])
        h=np.load(root/'cache'/f'task_{task}.npy',mmap_mode='r')[i]
        if cam.phase=='joint':
            cached=cam.from_hidden(torch.from_numpy(np.array(h)).cuda(),112)
        else:
            with np.load(root/'cache'/f'task_{task}.npz') as f:
                cached=torch.tensor(f['z'][i],device='cuda').float()
        cs=F.cosine_similarity(z,cached,dim=-1);kind=name.split('_')[1];word=cam.text[task]
        cut,expected=offline(net,z,q,prev,word,kind)
        oldcut,from_cache=offline(net,cached,q,prev,word,kind)
        live=Online(net,word,kind)
        live.prior=deque([((z[k:k+1]-net.zm)/net.zs,q[k:k+1],prev[k:k+1]) for k in range(HISTORY)],maxlen=HISTORY)
        predictions=[];actions=[]
        for t in range(TOTAL):
            j=HISTORY+t;live.cmd=prev[j:j+1]
            act,normalized=live.step(z[j],q[j].cpu().numpy(),t)
            predictions.append(normalized);actions.append(act)
        real=torch.stack(predictions);delta=float((real-expected).abs().max())
        a=(expected*net.ast+net.am).clamp(-1,1);a[:,6]=torch.where(a[:,6]>=0,1.,-1.)
        delta_native=float((torch.from_numpy(np.stack(actions)).cuda()-a).abs().max())
        cached_err=float((real-from_cache).abs().max())
        if live.cuts!=[0,cut] or oldcut!=cut or delta>.0002 or delta_native>.0002 or float(cs.min())<.998 or cached_err>.05:
            raise ValueError((name,ix,live.cuts,cut,oldcut,delta,delta_native,float(cs.min()),cached_err))
        result.append(dict(index=ix.tolist(),rgb_against_cached_min_cos=float(cs.min()),rgb_against_cached_max_difference=float((z-cached).abs().max()),native_vs_saved_features_max_normalized_action_error=cached_err,live_vs_batched_max_normalized_action_error=delta,live_vs_batched_native_command_max_error=delta_native,cuts=live.cuts))
    save(simroot/'parity'/(name+'.json'),dict(model=name,weight=sha(root/'models'/(name+'.pt')),windows=result))

def key(c,name):return f"{c['suite']}_{c['task']:02d}_{c['init']:02d}_{name}"

def reset(sim,c,name,net,cam):
    obs=sim.fresh_reset(c['suite'],c['task'],c['init'])
    if obs['max_steps']!=c['horizon']:raise ValueError(c)
    text=obs['task'];task_id=cam.ids[Vision.clean(text)]
    return dict(case=c,key=key(c,name),name=name,sim=sim,obs=obs,language=text,lang_id=task_id,motor=Online(net,cam.text[task_id],name.split('_')[1]),initial=sim.fingerprint(),frame=feature_digest(obs['img']),commands=[],poses=[],frames=[],times=[],t=0)

def finish(dest,r):
    c=r['case'];n=r['t'];m=r['motor']
    for i in range(0,n-TOTAL+1,TOTAL):
        times=[t-i for t in m.cuts if i<=t<i+TOTAL]
        assert len(times)==2 and times[0]==0 and LOW<=times[1]<=HIGH,times
        if r['name'].split('_')[1]=='fixed':assert times[1]==12
    frames=r['frames']+[r['obs']['img']];t=r['times']+[n]
    record=dict(**c,name=r['name'],language=r['language'],task_id=r['lang_id'],initial=r['initial'],initial_frame=r['frame'],steps=n,success=r['obs']['success'],time=t,images=frames,commands=r['commands'],q=r['poses'],cuts=m.cuts,turn=m.turns)
    p=dest/(r['key']+'.npz');tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**record)
    tmp.replace(p)

def wave(root,work,net,cam,sims,exe,pending,name):
    queue=iter(pending);active={};writers=[]
    def refill(slot):
        try:c=next(queue)
        except StopIteration:return
        active[slot]=reset(sims[slot],c,name,net,cam)
    for i in range(min(len(pending),len(sims))):refill(i)
    while active:
        ids=list(active);z=cam([active[i]['obs']['img'] for i in ids]);jobs={}
        for i,feat in zip(ids,z):
            r=active[i];obs=r['obs'];t=r['t']
            act,_=r['motor'].step(feat,obs['state'],t);r['commands'].append(act);r['poses'].append(obs['state'])
            if t%8==0:r['frames'].append(obs['img']);r['times'].append(t)
            jobs[i]=exe.submit(r['sim'].step,act)
        for i,job in jobs.items():
            r=active[i];r['obs'].update(job.result());r['t']+=1
            if r['obs']['done'] or r['t']==r['case']['horizon']:
                writers.append(exe.submit(finish,work/'records',r));del active[i];refill(i)
        for job in [j for j in writers if j.done()]:job.result();writers.remove(job)
    for job in writers:job.result()

@torch.inference_mode()
def main(a):
    root,work=a.root,a.work
    for sub in ('parity','records','log'): (work/sub).mkdir(exist_ok=True,parents=True)
    plan=json.loads((work/'native_protocol.json').read_text())
    while not (work/'native_lock.json').is_file():time.sleep(3)
    lock=json.loads((work/'native_lock.json').read_text())
    assert lock['protocol']==sha(work/'native_protocol.json')
    cam=Camera(root,work/'tasks.json')
    sims=[];start=time.monotonic()
    try:
        for i in range(a.batch):sims.append(Sim(port=23210+i,server=str(work/'code/sim_server.py'),log=str(work/'log'/f'sim_{i}.log')))
        with ThreadPoolExecutor(max_workers=2*a.batch) as ex:
            for seed in plan['seeds']:
                for phase in plan['phases']:
                    for kind in plan['kinds']:
                        name=f'{phase}_{kind}_{seed}'
                        while not (root/'models'/(name+'.json')).is_file():time.sleep(4)
                        assert lock['trained'][name]==sha(root/'models'/(name+'.pt'))
                        assert lock['parity'][name]==sha(work/'parity'/(name+'.json'))
                        net=cam.attach(root,name)
                        todo=[c for c in plan['cases'] if not (work/'records'/(key(c,name)+'.npz')).exists()]
                        print('run',name,len(todo),round(time.monotonic()-start),flush=True)
                        wave(root,work,net,cam,sims,ex,todo,name)
                        print('done',name,round(time.monotonic()-start),flush=True)
    finally:
        for s in sims:s.close()
    assert len(list((work/'records').glob('*.npz')))==plan['n']
    (work/'native.complete').write_text('ok\n')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('work',type=Path);a.add_argument('--batch',type=int,default=8);p=a.parse_args();torch.set_num_threads(1);main(p)
