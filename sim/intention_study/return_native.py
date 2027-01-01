"""Batched, from-reset native episodes. Only the official terminal bit is a fit target."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch
from native_env import Language,NativeEnvironment,rgb56
from return_policy import ReturnPolicy


def seed_for(*fields):
    return int.from_bytes(hashlib.sha256('/'.join(map(str,fields)).encode()).digest()[:8],'little')%(2**63)


def fingerprint(module):
    h=hashlib.sha256()
    for name,v in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


class Collector:
    def __init__(self,root,device,ports):
        self.root=root;self.device=device
        self.pool=ThreadPoolExecutor(max_workers=len(ports))
        self.envs=list(self.pool.map(lambda p:NativeEnvironment(p,root),ports))
        self.language=Language(root/'native/inputs')

    def close(self):
        for env in self.envs:env.close()
        self.pool.shutdown()

    @torch.inference_mode()
    def trajectories(self,motor,issuer,sigma,jobs,policy_sha):
        rows={}
        todo=[job for job in jobs if not job['path'].is_file()]
        for offset in range(0,len(todo),len(self.envs)):
            batch=todo[offset:offset+len(self.envs)];width=len(batch)
            reset=list(self.pool.map(lambda ej:ej[0].reset(ej[1]['suite'],ej[1]['task'],ej[1]['layout']),zip(self.envs,batch)))
            signatures=list(self.pool.map(lambda e:e.signature(),self.envs[:width]))
            contexts=[]
            for job,obs,sign in zip(batch,reset,signatures):
                contexts.append(dict(obs=obs,start=sign,features=deque(maxlen=12),previous=np.zeros(7,'f'),
                    policy=ReturnPolicy(motor,issuer,self.device,sigma,job['noise_seed']),
                    text=self.language(obs['task']),active=True,store={k:[] for k in ('q','a','launch','history','mean','token','photos','photo_ticks')},
                    instruction=obs['task']))
            tick=0
            while any(c['active'] for c in contexts):
                selection=[i for i,c in enumerate(contexts) if c['active']]
                items=[contexts[i] for i in selection]
                def tensor(v):return torch.as_tensor(v,device=self.device)
                f=tensor(np.stack([rgb56(c['obs']['img']) for c in items]))
                w=tensor(np.stack([rgb56(c['obs']['wrist']) for c in items]))
                ft,wt=motor.parent.frame_tokens(f,w)
                histories=[]
                for k,c in enumerate(items):
                    q=c['obs']['state'].copy()
                    c['features'].append((ft[k],wt[k],tensor(q),tensor(c['previous'])))
                    histories.append([c['features'][0]]*(12-len(c['features']))+list(c['features']))
                    c['store']['q'].append(q)
                    if tick%12==0:
                        c['store']['photos'].append(np.stack([rgb56(c['obs']['img']),rgb56(c['obs']['wrist'])]))
                        c['store']['photo_ticks'].append(tick)
                encoder_inputs=[torch.stack([torch.stack([r[j] for r in v]) for v in histories]) for j in range(4)]
                base=motor.parent.encode_tokens(*encoder_inputs,tensor(np.stack([c['text'] for c in items])))[:,-1]
                commands=[]
                for c,h in zip(items,base):
                    action,info=c['policy'].step_base(h,tick)
                    commands.append(action)
                    c['store']['a'].append(action.copy());c['previous']=action.copy()
                    rec=c['policy'].open_record
                    if rec is not None:
                        c['store']['launch'].append(tick)
                        for j,key in enumerate(('history','mean','token')):c['store'][key].append(rec[j])
                updates=list(self.pool.map(lambda pair:self.envs[pair[0]].step(pair[1]),zip(selection,commands)))
                for i,obs in zip(selection,updates):
                    c=contexts[i];c['obs']=obs
                    if obs.get('done',False) or tick+1>=int(reset[i]['max_steps']):
                        c['active']=False
                tick+=1
            for i,(job,c) in enumerate(zip(batch,contexts)):
                env=self.envs[i];goal=env.terminal()
                s=c['store'];s['q'].append(c['obs']['state'].copy());s['photo_ticks'].append(len(s['a']));s['photos'].append(np.stack([rgb56(c['obs']['img']),rgb56(c['obs']['wrist'])]))
                n=len(s['a']);np.testing.assert_array_equal(s['launch'],np.arange(0,n,10))
                p=job['path'];p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.part')
                with tmp.open('wb') as handle:
                    np.savez_compressed(handle,**{k:np.stack(v) for k,v in s.items()},
                        id=job['id'],suite=job['suite'],task=job['task'],layout=job['layout'],rep=job['rep'],
                        noise_seed=job['noise_seed'],goal=int(goal),start=c['start'],end=env.signature(),steps=n,
                        instruction=c['instruction'],policy_sha=policy_sha,sigma=sigma)
                tmp.replace(p)
        for job in jobs:
            with np.load(job['path'],allow_pickle=False) as f:
                assert str(f['policy_sha'])==policy_sha and int(f['noise_seed'])==job['noise_seed'] and float(f['sigma'])==sigma
                rows[(job['id'],job['rep'])]={k:f[k] for k in ('history','mean','token','goal','start','steps','launch')}
        return rows
