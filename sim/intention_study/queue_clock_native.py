"""Native timing-only collection with exact applied-command versus frozen queue checks."""
import numpy as np
import torch
from collections import deque
from return_native import Collector,rgb56
from queue_clock_policy import QueuePolicy


class QueueCollector(Collector):
    @torch.inference_mode()
    def trajectories(self,motor,issuer,sigma,jobs,policy_sha,clock="live",donors=None,measure=False):
        rows={}
        todo=[job for job in jobs if not job['path'].is_file()]
        for offset in range(0,len(todo),len(self.envs)):
            batch=todo[offset:offset+len(self.envs)];width=len(batch)
            reset=list(self.pool.map(lambda ej:ej[0].reset(ej[1]['suite'],ej[1]['task'],ej[1]['layout']),zip(self.envs,batch)))
            signatures=list(self.pool.map(lambda e:e.signature(),self.envs[:width]))
            contexts=[]
            for job,obs,sign in zip(batch,reset,signatures):
                contexts.append(dict(obs=obs,start=sign,features=deque(maxlen=12),previous=np.zeros(7,'f'),
                    policy=QueuePolicy(motor,issuer,self.device,sigma,job['noise_seed'],clock=clock,donors=donors),
                    text=self.language(obs['task']),active=True,store={k:[] for k in ('q','a','launch','history','mean','token','photos','photo_ticks','candidate','old_logit','event','h9','held','plans')},
                    instruction=obs['task']))
            tick=0
            while any(c['active'] for c in contexts):
                selection=[i for i,c in enumerate(contexts) if c['active']]
                items=[contexts[i] for i in selection]
                def tensor(v):return torch.as_tensor(v,device=self.device)
                f=tensor(np.stack([rgb56(c['obs']['img']) for c in items]))
                w=tensor(np.stack([rgb56(c['obs']['wrist']) for c in items]))
                pad=len(self.envs)-len(items)
                if pad:
                    f=torch.cat([f,f[-1:].expand(pad,*f.shape[1:])]);w=torch.cat([w,w[-1:].expand(pad,*w.shape[1:])])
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
                text=tensor(np.stack([c['text'] for c in items]))
                if pad:
                    encoder_inputs=[torch.cat([x,x[-1:].expand(pad,*x.shape[1:])]) for x in encoder_inputs];text=torch.cat([text,text[-1:].expand(pad,*text.shape[1:])])
                base=motor.parent.encode_tokens(*encoder_inputs,text)[:,-1]
                commands=[]
                for c,h in zip(items,base):
                    if measure:c['store'].setdefault('base_native',[]).append(h.cpu().numpy().copy())
                    action,info=c['policy'].step_base(h,tick)
                    commands.append(action)
                    c['store']['a'].append(action.copy());c['previous']=action.copy()
                    cand=c['policy'].hazard_record
                    if cand is not None:
                        for key,value in zip(('h9','held','old_logit','event','candidate'),cand):c['store'][key].append(value)
                    rec=c['policy'].open_record
                    if rec is not None:
                        c['store']['launch'].append(tick)
                        c['store']['plans'].append(info['plan'].copy())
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
                n=len(s['a']);opens=np.asarray(s['launch'],int)
                launch_at=np.searchsorted(opens,np.arange(n),side='right')-1
                np.testing.assert_array_equal(s['a'],np.array(s['plans'])[launch_at,np.arange(n)-opens[launch_at]])
                for block in range((n+19)//20):
                    phases=opens[(opens//20)==block]%20
                    assert phases[0]==0 and len(phases)<=2
                    if len(phases)==2:assert 5<=phases[1]<=15
                    if (block+1)*20<=n:assert len(phases)==2
                for key,shape in (('candidate',()),('event',()),('old_logit',()),('held',(96,)),('h9',(9,96))):
                    if not s[key]:s[key]=np.empty((0,*shape),np.float32)
                measured={}
                if measure:
                    audit=env.metrics()
                    measured={k:np.asarray(audit[k]) for k in ('objects','targets','grasp','rise','clauses')}
                    assert len(measured['grasp'])==n+1 and bool(measured['clauses'][-1].all())==bool(goal)
                p=job['path'];p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.part')
                with tmp.open('wb') as handle:
                    np.savez_compressed(handle,**{k:np.asarray(v) for k,v in s.items()},**measured,
                        id=job['id'],suite=job['suite'],task=job['task'],layout=job['layout'],rep=job['rep'],
                        noise_seed=job['noise_seed'],goal=int(goal),start=c['start'],end=env.signature(),steps=n,
                        instruction=c['instruction'],policy_sha=policy_sha,motor_sha=self.motor_sha,sigma=sigma,clock=clock)
                tmp.replace(p)
        for job in jobs:
            with np.load(job['path'],allow_pickle=False) as f:
                assert str(f['policy_sha'])==policy_sha and int(f['noise_seed'])==job['noise_seed'] and float(f['sigma'])==sigma and str(f['clock'])==clock
                rows[(job['id'],job['rep'])]={k:f[k] for k in ('goal','start','steps','launch','candidate','old_logit','event','h9','held')}
        return rows
