"""Route actual terminal success through sampled refreshes and arm controls as separate score terms."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from joint import System
from policy import H,K
from reward_source import TRAIN,SIGMA
from train_actor import ROOT,digest,atomic,language

METHODS=('full','blocked','clock','motor')


class Replay:
    def __init__(self,root,seed,weight):
        self.records=[];arrays=defaultdict(list);offset=0;self.index=[]
        directory=root/'reward/source'/str(seed)
        for case in TRAIN:
            group=[];noise_log={}
            for r in range(4):
                file=directory/f'{case[0]}_{case[1]}_{case[2]}_r{r}.npz'
                with np.load(file,allow_pickle=False) as v:
                    if str(v['actor'])!=weight or str(v['clock'])!=weight:raise ValueError('Training trace was not on policy')
                    a=v['applied'];n=len(a);calls=np.zeros(n,np.bool_);calls[v['calls']]=True
                    assert len(v['q'])==len(v['sampled'])==len(v['raw'])==n
                    h=v['hazards'];u=v['clock_uniform'];eps=v['arm_noise'];at=np.isfinite(h)
                    if not np.array_equal(calls[at],u[at]<h[at]):raise ValueError('Observed decisions differ from logged uniforms and hazards')
                    if not np.array_equal((v['proposed'][:,:6]+eps*SIGMA).astype('float32'),v['sampled']):raise ValueError('Unmatched motor noise')
                    noise_log[r]=(u,eps)
                    fields=dict(raw=v['raw'],q=v['q'],prev=np.concatenate([np.zeros((1,7),np.float32),a[:-1]]),
                          sample=v['sampled'],oldmu=v['proposed'][:,:6],haz=v['hazards'].astype('float32'),taken=calls)
                    for k,data in fields.items():arrays[k].append(data)
                    row=dict(case=case,repeat=r,success=int(v['success']),start=offset,length=n,task=int(v['lang']),calls=int(calls.sum()),
                             initial_camera=str(v['camera']),initial_physics=str(v['reset']))
                    group.append(row);self.records.append(row);offset+=n
            if len({(r['initial_camera'],r['initial_physics'],r['task']) for r in group})!=1:
                raise ValueError('Stochastic return baseline requires identical physical and sensory starts')
            for row in group:
                r=row['repeat'];clock_pair=r^2;motor_pair=r^1
                common_u=min(row['length'],group[motor_pair]['length']);common_e=min(row['length'],group[clock_pair]['length'])
                if not np.array_equal(noise_log[r][0][:common_u],noise_log[motor_pair][0][:common_u]):raise ValueError('Clock uniforms were not matched')
                if not np.array_equal(noise_log[r][1][:common_e],noise_log[clock_pair][1][:common_e]):raise ValueError('Motor noise was not matched')
                row['clock_advantage']=row['success']-group[clock_pair]['success'];row['motor_advantage']=row['success']-group[motor_pair]['success']
                self.index.extend((row['start'],row['start']+row['length']-1,row['start']+t,row['task'],row['clock_advantage'],row['motor_advantage']) for t in range(0,row['length'],20))
        self.d={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in arrays.items()}
        self.ix=torch.tensor(np.array(self.index),dtype=torch.float64,device='cuda')
        self.starts_with_signal=sum(any(x['success']!=y['success'] for x in self.records if x['case']==c for y in self.records if y['case']==c) for c in TRAIN)

        self.clock_pairs=sum(r['clock_advantage']!=0 for r in self.records)//2
        self.motor_pairs=sum(r['motor_advantage']!=0 for r in self.records)//2

    def __len__(self):return len(self.index)
    def batch(self,ind,lang):
        ix=self.ix[ind];first,end,start,task=ix[:,:4].long().unbind(1);adv=ix[:,4:].float()
        times=start[:,None]+torch.arange(1-H,K,device='cuda');indices=times.maximum(first[:,None]).minimum(end[:,None])
        x={k:self.d[k][indices if k in ('raw','q','prev') else indices[:,H-1:]] for k in self.d}
        valid=times[:,H-1:]<=end[:,None];haz=x['haz'];valid_gate=valid&torch.isfinite(haz)
        return dict(raw=x['raw'].float(),q=x['q'],prev=x['prev'],task=lang[task],
             sample=x['sample'],oldmu=x['oldmu'],oldlogit=torch.logit(torch.nan_to_num(haz,nan=.5).clamp(1e-5,1-1e-5)),
             eligible=valid_gate,taken=x['taken'].float(),valid=valid,adv=adv)


def forward(net,b,threshold,block):
    z=net.image(b['raw']).half().float()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        code=net.actor.observe(z,b['q'],b['prev'],b['task'])
        n=len(code);t=torch.arange(20,device=code.device)
        observed_second=b['taken'][:,6:15].bool()&b['valid'][:,6:15]
        second=observed_second.float().argmax(1)+6
        hist2=code[torch.arange(n,device=code.device)[:,None],second[:,None]+torch.arange(H,device=code.device)]
        hist=torch.cat([code[:,:H],hist2]);seq,_,_=net.actor.plan(hist)
    a=net.actor.native(seq.float())[:,:,:6];p0,p1=a.chunk(2)
    age=(t[None]-second[:,None]).clamp_min(0)
    uses_second=observed_second.any(1)[:,None]&(t[None]>=second[:,None])
    mu=torch.where(uses_second[:,:,None],p1[torch.arange(n,device=code.device)[:,None],age],p0)
    causal=code[:,H-1:].float();logit=net.clock(causal.detach() if block else causal)-threshold
    return logit,mu,z[:,H-1,0].float()


def terms(net,b,old,threshold,block,sigma):
    oldscore,oldpred=old
    newscore,newpred,z=forward(net,b,threshold,block)
    # Preserve the logged on-policy likelihood when batching alters last-bit arithmetic.
    clock=b['oldlogit']+(newscore-oldscore);motor=b['oldmu']+(newpred-oldpred)
    advantages=b['adv'];gate=b['eligible'];valid=b['valid']
    old_logp=-F.binary_cross_entropy_with_logits(b['oldlogit'],b['taken'],reduction='none')
    new_logp=-F.binary_cross_entropy_with_logits(clock,b['taken'],reduction='none')
    ratio_gate=(new_logp-old_logp).clamp(-4,4).exp()
    ratio_motor=(.5*(((b['sample']-b['oldmu'])/sigma).square()-((b['sample']-motor)/sigma).square()).sum(-1)).clamp(-4,4).exp()
    def objective(ratio,mask,adv):
        # A fixed mean duration/decision count per training set only scales each route's gradient.
        return -(torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv)*mask).sum()/max(len(adv),1)
    clock_reward=objective(ratio_gate,gate,advantages[:,0:1])/4.;motor_reward=objective(ratio_motor,valid,advantages[:,1:2])/20.
    oldp=b['oldlogit'].sigmoid()
    klg=((F.binary_cross_entropy_with_logits(clock,oldp,reduction='none')-F.binary_cross_entropy_with_logits(b['oldlogit'],oldp,reduction='none'))*gate).sum()/gate.sum().clamp_min(1)
    klm=(.5*((motor-b['oldmu'])/sigma).square().sum(-1)*valid).sum()/valid.sum().clamp_min(1)
    return clock_reward,motor_reward,klg,klm,z


def gradients(net,b,old,threshold,blocked,sigma):
    g,m,_,_,_=terms(net,b,old,threshold,blocked,sigma)
    groups=dict(frame=list(net.image.parameters()),mixer=list(net.actor.sensor.parameters()),command_head=list(net.actor.arm.parameters()),clock=list(net.clock.parameters()))
    allparams=sum((list(v) for v in groups.values()),[]);result={}
    for key,obj in [('terminal_clock',g),('terminal_motor',m)]:
        grad=torch.autograd.grad(obj,allparams,retain_graph=True,allow_unused=True);i=0;norm={}
        for name,params in groups.items():
            used=[v.float().square().sum() for v in grad[i:i+len(params)] if v is not None]
            norm[name]=float(torch.stack(used).sum().sqrt()) if used else 0.;i+=len(params)
        result[key]=norm
    return result


def fit(root,seed):
    from pathlib import Path
    source=root/'joint'/f'joint_{seed}.pt';sr=json.loads(source.with_suffix('.json').read_text());weight=digest(source);assert weight==sr['weights']
    replay=Replay(root,seed,weight);lang=language(root);base=torch.load(source,weights_only=True)
    ref=System('joint').cuda().eval();ref.load_state_dict(base['weights']);th=base['threshold'];sigma=torch.tensor(SIGMA,device='cuda')
    ids=torch.arange(len(replay),device='cuda');raw_gate=0.;raw_motor=0.
    with torch.no_grad():
        for ix in ids.split(40):
            b=replay.batch(ix,lang);score,mu,_=forward(ref,b,th,False)
            if b['eligible'].any():raw_gate=max(raw_gate,float((score-b['oldlogit']).abs()[b['eligible']].max()))
            raw_motor=max(raw_motor,float((mu-b['oldmu']).abs()[b['valid']].max()))
    out=root/'reward/models';out.mkdir(parents=True,exist_ok=True)
    sample=[]
    for column in (4,5):
        nonzero=ids[replay.ix[:,column]!=0]
        if len(nonzero):sample.append(nonzero[torch.linspace(0,len(nonzero)-1,min(24,len(nonzero)),device='cuda').long()])
    check=torch.unique(torch.cat(sample)) if sample else ids[:40]
    for method in METHODS:
        dst=out/f'{method}_{seed}.pt';receipt=dst.with_suffix('.json')
        if receipt.exists():continue
        torch.manual_seed(seed);net=System('joint').cuda().train();net.load_state_dict(base['weights'])
        opt=torch.optim.AdamW([dict(params=net.image.parameters(),lr=.000007),dict(params=net.actor.parameters(),lr=.000004),
                               dict(params=net.clock.parameters(),lr=.00008)],weight_decay=0.)
        # Use identical batch partitions for all arms and store frozen rebatched predictions with the same indexed examples.
        rng=torch.Generator(device='cuda').manual_seed(seed+8280);b=replay.batch(check,lang)
        with torch.no_grad():rlog,rmu,_=forward(ref,b,th,False)
        audit=gradients(net,b,(rlog,rmu),th,method=='blocked',sigma)
        if replay.clock_pairs and audit['terminal_clock']['clock']<=0:raise ValueError('No clock reward gradient despite matched terminal differences')
        if replay.motor_pairs and audit['terminal_motor']['command_head']<=0:raise ValueError('No motor reward gradient despite matched terminal differences')
        if audit['terminal_clock']['command_head']!=0 or audit['terminal_motor']['clock']!=0:raise ValueError('Route attribution failed')
        if method=='blocked' and audit['terminal_clock']['frame']!=0:raise ValueError('Stopped terminal gradient reached vision')
        if method!='blocked' and replay.clock_pairs and audit['terminal_clock']['frame']<=0:raise ValueError('No terminal clock gradient reached vision')
        updates=0;history=[]
        informative=(method!='motor' and replay.clock_pairs) or (method!='clock' and replay.motor_pairs)
        for epoch in range(4 if informative else 0):
            rows=[]
            for ix in torch.randperm(len(replay),device='cuda',generator=rng).split(24):
                b=replay.batch(ix,lang)
                # Reference forward uses exactly the same shapes as the candidate before evaluating likelihood ratios.
                with torch.no_grad():score0,mu0,_=forward(ref,b,th,False)
                g,m,kg,km,_=terms(net,b,(score0,mu0),th,method=='blocked',sigma)
                loss=0.
                if method!='motor':loss=loss+g+.12*kg
                if method!='clock':loss=loss+m+.12*km
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.8);opt.step();updates+=1
                rows.append([float(v.detach()) for v in (g,m,kg,km)])
            history.append(np.mean(rows,axis=0).tolist())
        net.eval();features=[]
        with torch.no_grad():
            for ix in ids[::4].split(48):
                _,_,z=forward(net,replay.batch(ix,lang),th,False);features.append(z)
            cls=torch.cat(features);eig=torch.linalg.eigvalsh(torch.cov(cls.T)).clamp_min(0);p=eig/eig.sum();rank=float((-(p*p.clamp_min(1e-9).log()).sum()).exp())
        tmp=dst.with_suffix('.part');torch.save(dict(weights=net.state_dict(),threshold=th,method=method),tmp);tmp.replace(dst)
        atomic(receipt,dict(seed=seed,method=method,weights=digest(dst),prior=weight,terminal_only=True,
            starts=len(TRAIN),runs=len(replay.records),terminal_goals=sum(r['success'] for r in replay.records),discordant_starts=replay.starts_with_signal,discordant_clock_pairs=replay.clock_pairs,discordant_motor_pairs=replay.motor_pairs,route_pairs=len(TRAIN)*2,
            applied_commands=sum(r['length'] for r in replay.records),proposal_calls=sum(r['calls'] for r in replay.records),training_blocks=len(replay),updates=updates,
            gradient=audit,gradient_sample_blocks=len(check),rank=rank,raw_batch_clock_max=raw_gate,raw_batch_motor_max=raw_motor,epochs=history,
            pairing=digest(Path(__file__).with_name('REWARD_PAIRING.md')),source_code=digest(Path(__file__)),protocol=digest(Path(__file__).with_name('REWARD.md')),start_outcomes=replay.records))


if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    for fit_seed in (11,22):fit(ROOT,fit_seed)
