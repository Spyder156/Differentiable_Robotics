"""Exact native causal policy interface shared by nominal, perturbed and episodic runs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from straight_runtime import VisualStream
from native_anchor import AnchorAssets
from sim_client import Sim
from train_actor import ROOT,digest,language
from policy import Actor,H
from clock import Clock

SUITES=('spatial','object','goal','10')
TEST=[(su,t,i) for i in (9,31) for t in (0,2,5,8) for su in SUITES]
STRESS=[(su,0,i) for i in (18,43) for su in SUITES]
TRAIN=[(su,t,i) for i in (4,26) for t in (1,3) for su in SUITES[:3]]
VAL=[(su,6,i) for i in (13,38) for su in SUITES[:3]]


class Assets:
    def __init__(self,root,variant,seed):
        self.root=root;self.variant=variant;self.seed=seed;self.vision=AnchorAssets()
        self.stream=VisualStream(None if variant=='dino' else root/'encoders'/(variant+'.pt'),root/'data/projections.npz','cuda')
        self.lang=language(root);self.actor=Actor().cuda().eval()
        path=root/'models'/f'{variant}_{seed}.pt';self.ck=digest(path)
        if self.ck!=json.loads(path.with_suffix('.json').read_text())['weight']:raise ValueError('Motor identity')
        self.actor.load_state_dict(torch.load(path,weights_only=True))
        locks=root/'locks';locks.mkdir(exist_ok=True)
        protocol=Path(__file__).with_name('PROTOCOL.md');fingerprints={f:digest(Path(__file__).with_name(f)) for f in ('policy.py','clock.py','straight_model.py','straight_runtime.py','native_engine.py','sim_client.py','sim_server.py')}
        spec=dict(protocol=digest(protocol),actor=self.ck,variant=variant,seed=seed,split=digest(root/'data/design.json'),projection=digest(root/'data/projections.npz'),
                  vision='base PCA' if variant=='dino' else digest(root/'encoders'/(variant+'.pt')),sources=fingerprints)
        lock=locks/f'{variant}_{seed}.json';encoded=json.dumps(spec,sort_keys=True)
        if lock.exists() and lock.read_text()!=encoded:raise ValueError('Frozen native source changed')
        if not lock.exists():lock.write_text(encoded)
        self.spec_hash=digest(lock);self.cache={}
    def clock(self,kind,stage):
        if kind=='fixed':return None,0.,''
        folder=self.root/('routers' if stage=='offline' else 'episodic')
        p=folder/f'{self.variant}_{self.seed}_{kind}.pt';r=json.loads(p.with_suffix('.json').read_text())
        if digest(p)!=r['weights'] or r['actor_sha256']!=self.ck:raise ValueError('Clock identity')
        v=torch.load(p,weights_only=True);model=Clock(kind).cuda().eval();model.load_state_dict(v['weights']);return model,float(v['threshold']),r['weights']

    def code(self,img,q,prev,task):
        # Use the same singleton DINO strides and half-precision storage point as the teacher records.
        key=hashlib.sha256(img.tobytes()).digest()
        if key not in self.cache:
            raw=self.vision.vision_batch([img])
            cell=self.stream.from_raw(raw).half().float()
            if len(self.cache)>2400:self.cache.clear()
            self.cache[key]=cell
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.actor.observe(self.cache[key][:,None],q[None,None],prev[None,None],self.lang[task:task+1])[0,0].float()


class Episode:
    def __init__(self,bank,kind,clock,threshold,task,case,rng,stress,stochastic):
        self.b=bank;self.kind=kind;self.clock=clock;self.threshold=threshold;self.task=task;self.case=case
        self.rng=rng;self.stress=stress;self.stochastic=stochastic;self.codes=[];self.calls=[];self.plan=None
        self.a=[];self.proposed=[];self.q=[];self.scores=[];self.hazards=[];self.rgb=[];self.frames=[]

    def action(self,obs):
        t=len(self.a);phase=t%20;q=torch.as_tensor(obs['state'],dtype=torch.float32,device='cuda')
        prev=torch.as_tensor(self.a[-1] if t else np.zeros(7,np.float32),device='cuda')
        c=self.b.code(obs['img'],q,prev,self.task);self.codes.append(c)
        cut=phase==0;score=np.nan;p=np.nan
        if self.kind=='fixed':cut=phase in (0,10)
        elif not cut and phase in range(6,15) and self.calls[-1]==t-phase:
            if phase==14:cut=True
            else:
                x=torch.stack(self.codes[t-phase:t+1])[None]
                score=float(self.clock(x)[0,-1])-self.threshold;p=float(torch.sigmoid(torch.tensor(score)))
                cut=self.rng.random()<p if self.stochastic else score>0
        if cut:
            recent=self.codes[-H:];hist=torch.stack([recent[0]]*(H-len(recent))+recent)[None]
            with torch.autocast('cuda',dtype=torch.bfloat16):seq,_,_=self.b.actor.plan(hist)
            self.plan=self.b.actor.native(seq.float())[0].cpu().numpy();self.calls.append(t)
        a=self.plan[t-self.calls[-1]].copy();self.proposed.append(a.copy())
        if self.stress and 26<=t<=31:a[0]=.8 if (self.case[1]+self.case[2])%2 else -.8
        self.a.append(a);self.q.append(obs['state'].copy());self.scores.append(score);self.hazards.append(p)
        if t%16==0:self.rgb.append(obs['img'][::2,::2].copy());self.frames.append(t)
        return a


class Native:
    def __init__(self,root=ROOT,port=18600,width=4):
        self.root=root
        self.sims=[Sim(port=port+i,server=str(root/'code/sim_server.py'),log=str(root/'logs'/f'sim_{port+i}.log')) for i in range(width)]
        self.pool=ThreadPoolExecutor(width)
    def close(self):
        self.pool.shutdown()
        for sim in self.sims:sim.close()
    @torch.inference_mode()
    def run(self,bank,kind,clock,th,clock_sha,cases,dest,stress=False,repeat=0,stochastic=False):
        dest.mkdir(parents=True,exist_ok=True);written=[]
        todo=[(c,dest/f'{c[0]}_{c[1]}_{c[2]}_r{repeat}.npz') for c in cases]
        todo=[(c,p) for c,p in todo if not p.exists()]
        for ix in range(0,len(todo),len(self.sims)):
            wave=todo[ix:ix+len(self.sims)];obs=list(self.pool.map(lambda it:self.sims[it[0]].fresh_reset(*it[1][0]),enumerate(wave)))
            phys=list(self.pool.map(lambda j:self.sims[j].fingerprint(),range(len(wave))))
            cams=[hashlib.sha256(v['img'].tobytes()+v['state'].tobytes()).hexdigest() for v in obs];eps=[]
            for j,(c,p) in enumerate(wave):
                uid=f'{c}/{bank.seed}/{repeat}'.encode();seed=int.from_bytes(hashlib.sha256(uid).digest()[:8],'little')
                eps.append(Episode(bank,kind,clock,th,bank.vision.task_id(obs[j]['task']),c,np.random.default_rng(seed),stress,stochastic))
            active=list(range(len(wave)));t=0
            while active:
                cmds=[eps[j].action(obs[j]) for j in active]
                replies=list(self.pool.map(lambda it:self.sims[it[0]].step(it[1]),zip(active,cmds)));pending=[]
                for j,r in zip(active,replies):
                    obs[j].update(r);e=eps[j]
                    if not r['done'] and t+1<obs[j]['max_steps']:pending.append(j);continue
                    c,p=wave[j];e.rgb.append(r['img'][::2,::2].copy());e.frames.append(t+1)
                    for b in range((t+1)//20):
                        cc=np.array(e.calls);w=cc[(cc>=20*b)&(cc<20*(b+1))]-20*b
                        if len(w)!=2 or w[0]!=0 or not 6<=w[1]<=14:raise ValueError('Two proposal budget')
                    temp=p.with_suffix('.part')
                    with temp.open('wb') as f:
                        np.savez_compressed(f,suite=c[0],task=c[1],init=c[2],seed=bank.seed,variant=bank.variant,kind=kind,actor=bank.ck,clock=clock_sha,policy_lock=bank.spec_hash,reset=phys[j],camera=cams[j],steps=t+1,success=bool(r['success']),stress=stress,applied=e.a,proposed=e.proposed,q=e.q,calls=e.calls,logits=e.scores,hazards=e.hazards,frames=e.frames,rgb=e.rgb,codes=torch.stack(e.codes).half().cpu().numpy() if stochastic else np.zeros(0,np.float16))
                    temp.replace(p);written.append(p)
                active=pending;t+=1
            print(dest.name,'native',wave[-1][0],flush=True)
        return written
