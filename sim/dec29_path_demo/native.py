"""Online issue, hold, step and renew an entire command path on real LIBERO resets."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from grasp_state import Features
from sim_client import Sim
from study import Policy,SEEDS,KINDS,TOTAL,HISTORY,HIGH,LOW

def write_json(path,data):
    temp=path.with_suffix('.part');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(path)

def cases():
    # Prespecified full held-out and familiar rosters; the half and source fit scopes are distinct.
    cases=[]
    for init in (7,39):
        for task in range(10):
            for suite in ('10','spatial','object','goal'):
                for seed in SEEDS:
                    for regime in (('full','quarter') if init==7 else ('full',)):
                        cases.append((suite,task,init,seed,regime,list(KINDS)))
    return cases

class Vision:
    def __init__(self,assets):
        self.net=Features(assets/'encoder_v1c/encoder_v1c_step6000.pt', Path(__file__).with_name('dinov2_base_config.json')).eval().cuda()
        self.mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        with np.load(assets/'text_clip.npz') as f:
            text=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.text=torch.from_numpy(text).float().cuda()
        self.ids={self.clean(s):int(i) for i,s in json.loads((assets/'tasks.json').read_text()).items()}

    @staticmethod
    def clean(s):return re.sub('[^a-z0-9 ]','',s.lower()).strip()

    def __call__(self,ims):
        a=[np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) for im in ims]
        n=len(a);a.extend([a[-1]]*(8-n))
        x=torch.from_numpy(np.stack(a)).permute(0,3,1,2).cuda().float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):out=self.net((x-self.mu)/self.sd)
        return out[:n].half().float()

class Online:
    def __init__(self,net,lang,kind,variation='normal',clock_head=None):
        self.net=net;self.lang=net.lang(lang[None]);self.kind=kind;self.mode=variation
        self.prior=deque(maxlen=HISTORY);self.mixed=deque(maxlen=3)
        self.cmd=torch.zeros(1,7,device='cuda');self.cuts=[];self.turns=[];self.survival=0
        self.hidden=None;self.clock_head=clock_head;self.clock_path=deque(maxlen=3)

    def recurrent(self,u,q,old):
        net=self.net
        v=torch.cat((net.visual(u),(q-net.qm)/net.qs,old,self.lang),-1)[:,None]
        h,self.hidden=net.memory(v,self.hidden)
        h=h[:,0];self.mixed.append(u+net.enrich(h))
        return h

    def step(self,z,q,t):
        net=self.net;phase=t%TOTAL;u=(z[None]-net.zm)/net.zs;q=torch.as_tensor(q,device='cuda')[None]
        item=(u,q,self.cmd)
        if phase==0:
            self.hidden=None;self.mixed.clear();self.survival=0.;self.second=False
            for tup in list(self.prior) if self.prior else [item]*HISTORY:self.recurrent(*tup)
        h=self.recurrent(*item);self.prior.append(item)
        a,b,c=self.mixed
        if self.clock_head is not None:
            if phase==0:
                self.clock_path.clear()
                self.active_plan=net.decode(c).reshape(1,HIGH,7)
            phase_index=torch.tensor([phase],device=c.device)
            self.clock_path.append(self.clock_head.contextual(c[:,None],h[:,None],self.active_plan,phase_index)[:,0])
        first=b-a;second=c-b
        turn=(F.normalize(second,dim=-1,eps=1e-6)-F.normalize(first,dim=-1,eps=1e-6)).norm(dim=-1)/2
        turn=torch.where((first.norm(dim=-1)>1e-6)&(second.norm(dim=-1)>1e-6),turn,0.)
        self.turns.append(float(turn))
        renew=phase==0
        if not self.second and LOW<=phase<=HIGH:
            if self.kind=='fixed' or self.mode=='forced12':cut=phase==12
            else:
                if self.clock_head is None:
                    rd=net.direct_visual;d=net.boundary(torch.cat([rd(c),rd(first),rd(second)],-1)).squeeze(-1)
                    logit=net.logit(turn,d,self.kind)
                else:
                    logit=self.clock_head.scores(*self.clock_path)
                self.survival+=float(F.logsigmoid(-logit));cut=self.survival<=np.log(.5) or phase==HIGH
            if cut:renew=True;self.second=True
        if renew:
            self.token=net.decode(c).reshape(HIGH,7);self.issue_h=h;self.age=0;self.cuts.append(t)
            if self.mode=='reverse_interior' and phase>0:
                length=TOTAL-phase
                self.token[1:length-1]=self.token[1:length-1].flip(0)
        held=self.token[self.age:self.age+1]
        delta=h-self.issue_h
        pred=held+net.feedback(torch.cat([held,delta],dim=-1))
        raw=(pred*net.ast+net.am).clamp(-1,1)
        raw[:,6]=torch.where(raw[:,6]>=0,1.,-1.)
        self.cmd=raw;self.age+=1
        return raw[0].cpu().numpy(),pred[0]

def load_actor(root,regime,kind,seed,language_width):
    state=torch.load(root/'models'/f'{regime}_{kind}_{seed}.pt',map_location='cuda',weights_only=True)
    stats={key:state[key] for key in ('zm','zs','qm','qs','am','ast')}
    net=Policy(stats,language_width).cuda().eval();net.load_state_dict(state);return net

def check(root,assets,vision):
    with np.load(root/'source_pixels.npz') as p:
        expected=p['expected'].astype('f')
        actual=torch.cat([vision(p['rgb'][i:i+8]) for i in range(0,len(expected),8)]).cpu().numpy()
    norm=np.linalg.norm(actual-expected)/(np.linalg.norm(expected-expected.mean(0))+1e-10)
    cos=(actual*expected).sum(1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(expected,axis=1))
    if cos.min()<.998 or norm>.13:raise ValueError(('camera parity',norm,cos.min()))
    source=json.loads((assets/'multichunk/cache/manifest.json').read_text())['splits']['train'][0]
    metrics={}
    for kind in KINDS:
        net=load_actor(root,'full',kind,11,vision.text.size(-1));lang=vision.text[source['task']]
        with np.load(assets/'encoder_v1c/features_all'/source['file']) as f:
            z,q,actions=[torch.from_numpy(f[k][:60]).float().cuda() for k in ('trained','state','actions')]
        t0=24;ix=torch.arange(t0-HISTORY,t0+TOTAL,device='cuda')
        prev=actions[ix-1]
        s,d,token,h=net.observe(z[ix][None],q[ix][None],prev[None],lang[None]);_,ch=net.distribution(s,d,kind)
        offline=net.trajectories(token,h,ch[:,None])[0,0]
        on=Online(net,lang,kind);on.prior=deque([((z[i:i+1]-net.zm)/net.zs,q[i:i+1],actions[i-1:i]) for i in range(t0-HISTORY,t0)],maxlen=HISTORY)
        forecasts=[]
        for t in range(TOTAL):
            on.cmd=actions[t0+t-1:t0+t]
            _,forecast=on.step(z[t0+t],q[t0+t].cpu().numpy(),t);forecasts.append(forecast)
        err=float((torch.stack(forecasts)-offline).abs().max())
        if on.cuts!=[0,int(ch)] or err>.001:raise ValueError(('offline/live mismatch',kind,on.cuts,ch,err))
        metrics[kind]=dict(cuts=on.cuts,maximum_command_error=err)
    write_json(root/'native_parity.json',dict(source_frames=len(cos),min_cos=float(cos.min()),
               centered_relative_error=float(norm),ordered_sequence=metrics))

def branch(root,sims,executor,vision,nets,case,condition,folder='native'):
    suite,task,init,seed,regime,modes=case
    key=f'{suite}_{task:02}_{init:02}_{regime}_{seed}_{condition}'
    path=root/folder/(key+'.npz')
    if path.exists():return
    variations={'geometry_forced':'forced12','geometry_reverse':'reverse_interior'}
    records=[]
    for sim,obs,name in zip(sims,executor.map(lambda s:s.fresh_reset(suite,task,init),sims),modes):
        kind='geometry' if name in variations else name
        model=nets[regime,kind,seed]
        motor,clock=model if isinstance(model,tuple) else (model,None)
        live=Online(motor,vision.text[vision.ids[vision.clean(obs['task'])]],kind,variations.get(name,'normal'),clock)
        records.append(dict(obs=obs,state=sim.fingerprint(),image=hashlib.sha256(obs['img'].tobytes()).hexdigest(),
            model=live,sim=sim,steps=0,active=True,action=[],applied=[],q=[],images=[],timestamps=[],name=name))
    if len({(r['state'],r['image']) for r in records})!=1:raise ValueError(('unmatched reset',key))
    for t in range(records[0]['obs']['max_steps']):
        active=[r for r in records if r['active']]
        if not active:break
        feats=vision([r['obs']['img'] for r in active]);jobs=[]
        for z,r in zip(feats,active):
            obs=r['obs'];action,_=r['model'].step(z,obs['state'],t)
            applied=action.copy()
            if condition=='pulse' and 42<=t<48:
                applied[:2]=np.clip(applied[:2]+np.array([.35,-.35],dtype='f'),-1,1)
            r['action'].append(action);r['applied'].append(applied);r['q'].append(obs['state'])
            if t%16==0:r['images'].append(obs['img'][::4,::4]);r['timestamps'].append(t)
            jobs.append(executor.submit(r['sim'].step,applied))
        for r,job in zip(active,jobs):
            r['obs'].update(job.result());r['steps']+=1;r['active']=not r['obs']['done']
    fields=dict(key=key,suite=suite,task=task,init=init,regime=regime,seed=seed,condition=condition,
                modes=modes,initial=records[0]['state'],frame=records[0]['image'])
    for r in records:
        name=r['name'];m=r['model'];n=r['steps']
        for t in range(0,n-TOTAL+1,TOTAL):
            if sum(t<=c<t+TOTAL for c in m.cuts)!=2:raise ValueError(('timing quota',name,t))
        fields.update({f'{name}_{k}':v for k,v in dict(success=r['obs']['success'],steps=n,cuts=m.cuts,
            angle=m.turns,commands=r['action'],applied=r['applied'],q=r['q'],
            rgbs=r['images']+[r['obs']['img'][::4,::4]],times=r['timestamps']+[n]).items()})
    with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**fields)
    path.with_suffix('.part').replace(path)
    print(key,*[int(r['obs']['success']) for r in records],flush=True)

@torch.inference_mode()
def run(root,assets,lane,lanes):
    vision=Vision(assets)
    if lane==0:check(root,assets,vision)
    else:
        import time
        for _ in range(180):
            if (root/'native_parity.json').exists():break
            time.sleep(2)
        if not (root/'native_parity.json').exists():raise RuntimeError('Native camera/sequence parity missing')
    nets={(r,k,s):load_actor(root,r,k,s,vision.text.size(-1)) for r in ('full','quarter') for k in KINDS for s in SEEDS}
    requests=[(case,'clean') for case in cases()]
    for t in range(10):
        for suite in ('10','spatial'):
            for seed in SEEDS:
                requests.append(((suite,t,39,seed,'full',list(KINDS)),'pulse'))
                requests.append(((suite,t,39,seed,'full',['geometry','geometry_forced','geometry_reverse']),'token'))
    (root/'native').mkdir(exist_ok=True)
    sims=[]
    try:
        for j in range(3):sims.append(Sim(port=22900+lane*5+j,server=str(root/'code/sim_server.py'),log=str(root/f'sim_{lane}_{j}.log')))
        with ThreadPoolExecutor(max_workers=3) as ex:
            for i,(case,condition) in enumerate(requests):
                if i%lanes==lane:branch(root,sims,ex,vision,nets,case,condition)
    finally:
        for s in sims:s.close()
    (root/f'native_lane{lane}.complete').write_text('ok')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('--assets',type=Path,default=Path('/workspace/aktok'));a.add_argument('--lane',type=int,default=0);a.add_argument('--lanes',type=int,default=2)
    p=a.parse_args();torch.set_num_threads(1);run(p.root,p.assets,p.lane,p.lanes)
