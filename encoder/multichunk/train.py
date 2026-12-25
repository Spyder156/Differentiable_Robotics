"""Train streaming destination plans with counterfactual action loss on multiple consecutive chunks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from anchor import BASE,D,components
from multichunk import MAX_AGE,MIN_AGE,Mixer,logits


def read_episodes(cache,rows,inertia=False,min_length=64):
    result=[]
    for row in rows:
        with np.load(cache/'episodes'/row['file']) as z:
            if len(z['a'])<min_length:continue
            episode=dict(**row,**{k:torch.from_numpy(z[k]).cuda().float() for k in ('z','q','a','anchor')})
            if inertia:
                with np.load(BASE.parent.parent/'encoder_v1c/features_all'/row['file']) as visual:
                    if int(visual['episode_index'])!=row['id'] or not np.array_equal(visual['actions'],z['a']):raise ValueError('Misaligned INERTIA features')
                    episode['inertia']=torch.from_numpy(visual['trained']).cuda().half()
            result.append(episode)
    return result


def window_batch(model,episodes,starts,length):
    zs=pad_sequence([e['z'][:s+length] for e,s in zip(episodes,starts)],batch_first=True)
    qs=pad_sequence([e['q'][:s+length] for e,s in zip(episodes,starts)],batch_first=True)
    acts=pad_sequence([e['a'][:s+length] for e,s in zip(episodes,starts)],batch_first=True)
    inertia=pad_sequence([e['inertia'][:s+length] for e,s in zip(episodes,starts)],batch_first=True) if model.inertia_dim else None
    prev=F.pad(acts[:,:-1],(0,0,1,0));h,_=model.sequence(zs,qs,prev,inertia=inertia)
    idx=torch.as_tensor(starts,device=zs.device)[:,None]+torch.arange(length,device=zs.device)[None];row=torch.arange(len(episodes),device=zs.device)[:,None]
    return zs[row,idx],h,row,idx,acts[row,idx]


def sample(score,mode,rng,copies):
    base=np.repeat(score,copies,axis=0);n,L=base.shape;ages=np.zeros((n,L),dtype=int);cuts=np.zeros((n,L),dtype=bool);cuts[:,0]=True
    last=np.zeros(n,dtype=int);noise=rng.uniform(size=(n,L))
    for t in range(1,L):
        age=t-last;ages[:,t]=age;hazard=1/(1+np.exp(-np.clip(logits(base[:,t],age),-20,20)))
        cut=(age==MAX_AGE)|((age>=MIN_AGE)&(noise[:,t]<hazard));cut=(age==10) if mode=='fixed' else cut
        cuts[:,t]=cut;last[cut]=t
    return ages,cuts


@torch.no_grad()
def prior(pol,scene,memory,lengths):
    # Vectorized original Policy with variable-length *completed* token histories.
    ks=torch.arange(memory.shape[1]+1,device=scene.device);x=torch.cat([pol.scene(scene)[:,None],pol.inp(memory)],1)+pol.pos(ks)[None]
    causal=torch.ones(len(ks),len(ks),dtype=torch.bool,device=scene.device).triu(1);padding=ks[None]>lengths[:,None]
    out=pol.net(x,mask=causal,src_key_padding_mask=padding)
    return pol.out(out[torch.arange(len(scene),device=scene.device),lengths])


def segment_costs(model,pol,dec,episode,offset,z,h,truth,cuts,copies,norm,rng,contrast=True):
    device=z.device;n,L=cuts.shape;batch=len(episode);trajectory=np.repeat(np.arange(batch),copies);traj=torch.tensor(trajectory,device=device)
    segments=[np.r_[np.flatnonzero(c),L] for c in cuts];prefix=np.repeat(np.asarray(offset)//10,copies);scene=torch.stack([e['z'][0] for e in episode])[traj]
    max_chunks=max(len(s)-1 for s in segments);max_memory=int(prefix.max())+max_chunks
    memory=z.new_zeros(n,max_memory,2*D)
    for i,(e,s) in enumerate(zip(episode,offset)):
        k=s//10
        if k:memory[i*copies:(i+1)*copies,:k]=torch.cat([e['z'][:s:10],e['anchor'][:k]],-1)
    groups=[];base_by_key={};idx=torch.arange(n,device=device)
    for k in range(max_chunks):
        active=np.array([i for i,s in enumerate(segments) if k+1<len(s)]);ix=torch.tensor(active,device=device)
        source=traj[ix];starts=np.array([segments[i][k] for i in active]);ends=np.array([segments[i][k+1] for i in active]);st=torch.tensor(starts,device=device)
        count=torch.as_tensor(prefix[active]+k,device=device);mem=memory[ix,:int(count.max())]
        bmove=prior(pol,scene[ix],mem,count);move=model.destination_move(bmove,h[source,st]);orig=z[source,st]
        memory[ix,count]=torch.cat([orig,move],-1).detach();groups.append((active,source,starts,ends,orig,move))
        for j,i in enumerate(active):base_by_key[(i,k)]=bmove[j]
    path=torch.tensor(np.concatenate([g[0] for g in groups]),device=device);src=torch.cat([g[1] for g in groups]);starts=torch.tensor(np.concatenate([g[2] for g in groups]),device=device)
    ends=torch.tensor(np.concatenate([g[3] for g in groups]),device=device);startz=torch.cat([g[4] for g in groups]);moves=torch.cat([g[5] for g in groups]);length=ends-starts
    ts=torch.arange(int(length.max()),device=device)[None];t=(starts[:,None]+ts).clamp(max=L-1);valid=ts<length[:,None];obs=z[src[:,None],t]
    pred=dec(obs,startz+moves,startz,~valid);goal=(truth[src[:,None],t]-norm['a_mean'])/norm['a_std'];cost=(pred-goal).abs().mean(-1)
    costs=z.new_zeros(n,L).index_put((path[:,None].expand_as(t)[valid],t[valid]),cost[valid]);regs=moves.square().mean()*0
    if not contrast:return costs,None
    entries=[]
    for k,(active,_,lo,hi,_,_) in enumerate(groups):
        for i,s,e in zip(active,lo,hi):
            if e-s>MIN_AGE and (i,k+1) in base_by_key:
                t0=int(rng.integers(s+MIN_AGE,e));entries.append((i,k,t0,min(4,e-t0),t0-s))
    if not entries:return costs,None
    i,k,t0,dur,age=map(np.array,zip(*entries));ii=torch.tensor(i,device=device);ss=traj[ii];tt=torch.tensor(t0,device=device);age=torch.tensor(age,device=device)
    ttgrid=(tt[:,None]+torch.arange(4,device=device)[None]).clamp(max=L-1);v=torch.arange(4,device=device)[None]<torch.tensor(dur,device=device)[:,None]
    with torch.no_grad():
        base=torch.stack([base_by_key[(a,b+1)] for a,b in zip(i,k)]);newstart=z[ss,tt];mv=model.destination_move(base,h[ss,tt]);alt=dec(z[ss[:,None],ttgrid],newstart+mv,newstart,~v)
        label=(truth[ss[:,None],ttgrid]-norm['a_mean'])/norm['a_std'];delta=((alt-label).abs().mean(-1)-costs[ii[:,None],ttgrid]).mul(v).sum(-1)/v.sum(-1)
    return costs,(ss,tt,age,delta)


def objective(model,pol,dec,episode,offset,L,mode,copies,norm,rng):
    z,full,row,idx,a=window_batch(model,episode,offset,L);h=full[row,idx];score=model.scores(full,mode)[row,idx]
    ages,cuts=sample(score.detach().cpu().numpy(),mode,rng,copies)
    cost,cf=segment_costs(model,pol,dec,episode,offset,z,h,a,cuts,copies,norm,rng,mode!='fixed');direct=cost.mean();zero=direct*0
    if mode=='fixed':return direct,(float(direct.detach()),0.,0.,float(cuts.sum()/len(cuts)))
    ages=torch.from_numpy(ages).to(z.device);cuts_t=torch.from_numpy(cuts).to(z.device);sc=score.repeat_interleave(copies,dim=0);lg=logits(sc,ages)
    eligible=(ages>=MIN_AGE)&(ages<MAX_AGE);logprob=-F.binary_cross_entropy_with_logits(lg,cuts_t.float(),reduction='none')
    # Group baseline compares independent sampled schedules for the identical
    # demonstration; all actual multi-chunk decoder action costs enter the return.
    with torch.no_grad():
        utility=cost.detach()+.025*cuts_t
        future=utility.flip(1).cumsum(1).flip(1).reshape(len(episode),copies,L)
        advantage=(future-(future.sum(1,keepdim=True)-future)/(copies-1)).reshape_as(cost).clamp(-4,4)
    credit=(logprob*advantage*eligible).sum()/eligible.sum().clamp_min(1)
    comparison=zero if cf is None else (torch.sigmoid(logits(score[cf[0],cf[1]],cf[2]))*cf[3].clamp(-.5,.5)).mean()
    loss=direct+.7*credit+2.0*comparison
    return loss,(float(direct.detach()),float(credit.detach()),float(comparison.detach()),float(cuts.sum()/len(cuts)))


@torch.inference_mode()
def calibrate(model,val,mode):
    if mode=='fixed':return 0.,{'fixed':True}
    sequences=[]
    for i in range(0,len(val),16):
        part=val[i:i+16];zs,qs,acts=[pad_sequence([e[k] for e in part],batch_first=True) for k in ('z','q','a')]
        inertia=pad_sequence([e['inertia'] for e in part],batch_first=True) if model.inertia_dim else None
        h,_=model.sequence(zs,qs,F.pad(acts[:,:-1],(0,0,1,0)),inertia=inertia);scores=model.scores(h,mode).cpu().numpy()
        sequences.extend(s[:len(e['z'])] for s,e in zip(scores,part))
    n=len(sequences);long=max(map(len,sequences));S=np.zeros((n,long));lens=np.array(list(map(len,sequences)))
    for i,s in enumerate(sequences):S[i,:len(s)]=s
    bounds=np.linspace(-5.,5.,221);last=np.zeros((n,len(bounds)),int);calls=np.ones_like(last);target=int(sum((len(s)+9)//10 for s in sequences))
    for t in range(1,long):
        age=t-last;trigger=((age>=MAX_AGE)|((age>=MIN_AGE)&(logits(S[:,t,None],age)>=bounds[None])))&(t<lens[:,None]);calls+=trigger;last=np.where(trigger,t,last)
    totals=calls.sum(0);winner=int(np.argmin(abs(totals-target)+1.e-5*abs(bounds)))
    return float(bounds[winner]),dict(target=target,calls=int(totals[winner]),frames=int(lens.sum()),episodes=n)


def run(args):
    cache=args.root/'cache';manifest=json.loads((cache/'manifest.json').read_text());train=read_episodes(cache,manifest['splits']['train'],args.inertia);val=read_episodes(cache,manifest['splits']['validation'],args.inertia);out=args.root/('inertia_models' if args.inertia else 'models');out.mkdir(exist_ok=True)
    if args.inertia:
        sample=torch.cat([e['inertia'][::7] for e in train]).float();imean=sample.mean(0);istd=sample.std(0).clamp_min(.01);del sample
    pol,dec=components('cuda');norm={k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in dict(np.load(BASE/'norm.npz')).items()};torch.set_float32_matmul_precision('high')
    for seed in args.seeds:
        for mode in args.modes:
            dest=out/f'{mode}_s{seed}.pt'
            if dest.exists():continue
            torch.manual_seed(seed);model=Mixer(2304 if args.inertia else 0).cuda()
            if args.inertia:model.imu_mean.copy_(imean);model.imu_std.copy_(istd)
            rng=np.random.default_rng(seed);opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.005);start=time.time();history=[]
            for step in range(1,args.steps+1):
                episodes=[train[i] for i in rng.integers(len(train),size=args.batch)];starts=[10*int(rng.integers((len(e['a'])-args.length)//10+1)) for e in episodes]
                # Identical data sampling for all arms: policy-rollout randomness has its own stream.
                schedule_rng=np.random.default_rng(100000*seed+step);loss,stats=objective(model,pol,dec,episodes,starts,args.length,mode,args.copies,norm,schedule_rng)
                if not torch.isfinite(loss):raise ValueError((mode,seed,step,'nonfinite objective'))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                if step%50==0 or step==1:history.append([step,*stats]);print(mode,seed,step,stats,'sec',round(time.time()-start,1),flush=True)
            model.eval();threshold,cal=calibrate(model,val,mode);ck=dict(model=model.state_dict(),inertia_dim=model.inertia_dim,seed=seed,mode=mode,threshold=threshold,calibration=cal,steps=args.steps,window=args.length,copies=args.copies,anchor=manifest['anchor'])
            tmp=dest.with_suffix('.part');torch.save(ck,tmp);tmp.replace(dest)
            (out/f'{mode}_s{seed}.json').write_text(json.dumps(dict(seed=seed,mode=mode,threshold=threshold,calibration=cal,steps=args.steps,batch=args.batch,copies=args.copies,history=history,sha256=sha256(dest.read_bytes()).hexdigest(),manifest_sha256=sha256((cache/'manifest.json').read_bytes()).hexdigest()),indent=2));print('sealed',dest,threshold,cal,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--inertia',action='store_true');p.add_argument('--steps',type=int,default=600);p.add_argument('--batch',type=int,default=6);p.add_argument('--length',type=int,default=60);p.add_argument('--copies',type=int,default=3);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--modes',nargs='+',choices=['fixed','geometry','free'],default=['geometry','fixed','free']);run(p.parse_args())
