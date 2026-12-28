"""Equal-call variable-length action plans, with dense risk and causal feedback."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

V=2304
TOTAL=24
LOW=6
HIGH=18
HISTORY=4
SEEDS=(11,22,33)
KINDS=('fixed','direct','geometry')

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def native_array(a):
    return torch.from_numpy(np.ascontiguousarray(a))

class Episodes:
    def __init__(self,assets):
        self.split=json.loads((assets/'multichunk/cache/manifest.json').read_text())['splits']
        with np.load(assets/'text_clip.npz') as f:
            words=f['tokens'];mask=f['mask']
            self.language=native_array((words*mask[...,None]).sum(1)/mask.sum(1)[:,None]).float().cuda()
        self.rows={}; vision=[]; robot=[]; applied=[];n=0
        for records in self.split.values():
            for row in records:
                with np.load(assets/'encoder_v1c/features_all'/row['file']) as f:
                    if row['task']!=int(f['task_index']):raise ValueError(row)
                    z,q,a=f['trained'],f['state'],f['actions']
                if z.shape!=(len(a),V) or len(q)!=len(a):raise ValueError(row)
                self.rows[row['id']]=(n,len(a),row['task'])
                n+=len(a);vision.append(z);robot.append(q);applied.append(a)
        self.z=native_array(np.concatenate(vision)).cuda()
        self.q=native_array(np.concatenate(robot)).float().cuda()
        self.a=native_array(np.concatenate(applied)).float().cuda()
        self.offsets=torch.arange(-HISTORY,TOTAL,device='cuda')

    def records(self,part,regime):
        rows=self.split[part]
        if part!='unseen' and regime=='quarter':
            tasks=sorted({r['task'] for r in self.split['train']},key=lambda t:hashlib.sha256(f'quarter-family/{t}'.encode()).digest())[:8]
            rows=[r for r in rows if r['task'] in tasks]
        return rows

    def window(self,rows,rng=None,windows=1):
        out=[]
        for r in rows:
            base,n,task=self.rows[r['id']]
            if n<TOTAL:raise ValueError(('short episode',r,n))
            starts=rng.integers(0,n-TOTAL+1,size=windows) if rng is not None else np.rint(np.linspace(0,n-TOTAL,windows+2)[1:-1]).astype(int)
            out.extend([(base,int(start),task,r['id']) for start in starts])
        return np.asarray(out)

    def batch(self,index):
        idx=native_array(index).long().cuda()
        base=idx[:,0,None]; tick=(idx[:,1,None]+self.offsets).clamp_min(0); pos=base+tick
        old=self.a[base+(tick-1).clamp_min(0)]*(tick>0)[:,:,None]
        return self.z[pos].float(),self.q[pos],old,self.language[idx[:,2]],self.a[pos[:,HISTORY:]]

    def stats(self,rows):
        # Source only; sample all tasks and times with a bounded stride.
        poses=[]; actions=[]; frames=[]
        for r in rows:
            off,n,_=self.rows[r['id']]
            inds=torch.arange(off,off+n,19,device='cuda')
            poses.append(self.q[inds]); actions.append(self.a[inds]);frames.append(self.z[inds])
        pose=torch.cat(poses);act=torch.cat(actions);z=torch.cat(frames).float()
        return dict(qm=pose.mean(0),qs=pose.std(0).clamp_min(.005),am=act.mean(0),ast=act.std(0).clamp_min(.05),
                    zm=z.mean(0),zs=(z-z.mean(0)).square().mean().sqrt().clamp_min(.001))

class Policy(nn.Module):
    def __init__(self,stats,lang_size):
        super().__init__()
        for name,value in stats.items():self.register_buffer(name,value)
        self.lang=nn.Sequential(nn.Linear(lang_size,64),nn.LayerNorm(64),nn.GELU())
        self.visual=nn.Sequential(nn.Linear(V,128),nn.LayerNorm(128),nn.GELU())
        self.memory=nn.GRU(128+64+15,128,batch_first=True)
        self.enrich=nn.Linear(128,V)
        self.decode=nn.Sequential(nn.Linear(V,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,HIGH*7))
        self.feedback=nn.Sequential(nn.Linear(128+7,64),nn.GELU(),nn.Linear(64,7))
        nn.init.zeros_(self.feedback[-1].weight);nn.init.zeros_(self.feedback[-1].bias)
        self.boundary=nn.Sequential(nn.Linear(3*128,64),nn.GELU(),nn.Linear(64,1))
        self.direct_visual=nn.Linear(V,128)
        self.register_buffer('threshold',torch.tensor(.6))
        self.register_buffer('times',torch.arange(TOTAL),persistent=False)
        self.register_buffer('cuts',torch.arange(LOW,HIGH+1),persistent=False)

    def observe(self,z,q,prev,language):
        u=(z-self.zm)/self.zs;lang=self.lang(language)[:,None].expand(-1,z.size(1),-1)
        h=self.memory(torch.cat((self.visual(u),(q-self.qm)/self.qs,prev,lang),-1))[0]
        mixed=u+self.enrich(h)
        dv=mixed[:,1:]-mixed[:,:-1]
        tang=F.normalize(dv,dim=-1,eps=1e-6)
        moving=(dv[:,1:].norm(dim=-1)>1e-6)&(dv[:,:-1].norm(dim=-1)>1e-6)
        angle=torch.where(moving,(tang[:,1:]-tang[:,:-1]).norm(dim=-1)/2,0.)
        score=angle[:,HISTORY-2:]
        zt=mixed[:,HISTORY:]
        # Direct reader sees both current state and full incoming/outgoing displacements.
        rd=self.direct_visual
        di=self.boundary(torch.cat([rd(zt),rd(dv[:,HISTORY-2:-1]),rd(dv[:,HISTORY-1:])],-1)).squeeze(-1)
        token=self.decode(zt).reshape(-1,TOTAL,HIGH,7)
        return score,di,token,h[:,HISTORY:]

    def logit(self,score,direct,kind):
        if kind=='geometry':return (score-self.threshold)/.085
        return direct-2.0

    def distribution(self,score,direct,kind):
        if kind=='coverage':
            p=score.new_full((len(score),len(self.cuts)),1/len(self.cuts))
            return p,torch.full((len(score),),12,device=score.device,dtype=torch.long)
        if kind=='fixed':
            p=score.new_zeros(len(score),len(self.cuts));p[:,12-LOW]=1
            return p,torch.full((len(score),),12,device=score.device,dtype=torch.long)
        logits=self.logit(score,direct,kind)[:,LOW:HIGH]
        lp=F.logsigmoid(-logits)
        before=F.pad(lp.cumsum(-1),(1,0),value=0)
        p=(before+F.pad(F.logsigmoid(logits),(0,1),value=0)).exp()
        # First time the accumulated conditional stop probability exceeds one half.
        chosen=LOW+(lp.cumsum(-1)>np.log(.5)).sum(-1)
        return p,chosen

    def trajectories(self,token,memory,cutpoints,donor=None,stale=False):
        # Compute every within-token command in order; cutpoints may be global or per example.
        b=len(token);t=self.times[None,None,:]
        if cutpoints.ndim==1: cutpoints=cutpoints[None,:].expand(b,-1)
        starts=torch.where(t>=cutpoints[:,:,None],cutpoints[:,:,None],0)
        age=t-starts;batch=torch.arange(b,device=token.device)[:,None,None]
        held=token if donor is None else donor
        u=held[batch,starts,age]
        diff=memory[:,None]-memory[batch,starts]
        if stale:diff=torch.zeros_like(diff)
        return u+self.feedback(torch.cat([u,diff],-1))

    def forward(self,batch,kind):
        score,di,token,h=self.observe(*batch[:4]);p,ch=self.distribution(score,di,kind)
        target=(batch[-1]-self.am)/self.ast
        pred=self.trajectories(token,h,self.cuts)
        per=F.smooth_l1_loss(pred,target[:,None].expand_as(pred),reduction='none').mean((-2,-1))
        return (p*per).sum(1).mean(),ch

@torch.no_grad()
def evaluate(net,ds,idx,kind):
    vals=[]; cuts=[]; pose=[]; endpoint=[]; target=[]; gripper=[]; stems=[]; stale=[]; tokens=[];contexts=[]
    for pos in range(0,len(idx),32):
        batch=ds.batch(idx[pos:pos+32])
        s,d,token,h=net.observe(*batch[:4]);_,ch=net.distribution(s,d,kind)
        pred=net.trajectories(token,h,ch[:,None])[:,0]
        frozen=net.trajectories(token,h,ch[:,None],stale=True)[:,0]
        ref=(batch[-1]-net.am)/net.ast
        vals.append((pred-ref).abs().mean((-2,-1)).cpu().numpy());stale.append((frozen-ref).abs().mean((-2,-1)).cpu().numpy())
        cuts.append(ch.cpu().numpy());stems.append((pred[:,:,:6]-ref[:,:,:6]).abs().mean((-2,-1)).cpu().numpy())
        gripper.append((((pred*net.ast+net.am)[:,:,6]>=0)==(batch[-1][:,:,6]>=0)).float().mean(1).cpu().numpy())
        pose.append(batch[1][:,HISTORY,:3].cpu().numpy());endpoint.append(batch[1][:,-1,:3].cpu().numpy())
        target.append(ref.cpu().numpy()); tokens.append(token.half().cpu()); contexts.append(h.half().cpu())
    return dict(error=np.concatenate(vals),stale=np.concatenate(stale),cut=np.concatenate(cuts),arm=np.concatenate(stems),
                grip=np.concatenate(gripper),start=np.concatenate(pose),end=np.concatenate(endpoint),target=np.concatenate(target),
                tokens=torch.cat(tokens),contexts=torch.cat(contexts))

@torch.no_grad()
def deployment_loss(net,ds,idx,kind):
    errs=[]
    for pos in range(0,len(idx),32):
        batch=ds.batch(idx[pos:pos+32]);s,d,tok,h=net.observe(*batch[:4]);_,ch=net.distribution(s,d,kind)
        true=(batch[-1]-net.am)/net.ast
        if kind=='coverage':
            preds=net.trajectories(tok,h,net.cuts)
            errs.append((preds-true[:,None]).abs().mean((1,2,3)))
        else:
            pred=net.trajectories(tok,h,ch[:,None])[:,0]
            errs.append((pred-true).abs().mean((-2,-1)))
    return torch.cat(errs).mean().item()

def fit(ds,root,regime,kind,seed,steps):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);train=ds.records('train',regime)
    val=ds.window(ds.records('validation',regime));test=ds.window(ds.records('unseen',regime),windows=4)
    stats=ds.stats(train);net=Policy(stats,ds.language.shape[-1]).cuda()
    # All arms share initialization and source-only geometric calibration, before any labels.
    with torch.no_grad():
        cal=ds.window(train[::5]);angles=[]
        for k in range(0,len(cal),32):angles.append(net.observe(*ds.batch(cal[k:k+32])[:4])[0][:,LOW:HIGH].reshape(-1))
        net.threshold.copy_(torch.quantile(torch.cat(angles),.85))
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.005)
    base=root/f'{regime}_{kind}_{seed}';history=[];best=np.inf;stamp=time.monotonic();beststep=0
    for step in range(steps+1):
        if step%300==0 or step==steps:
            err=deployment_loss(net,ds,val,kind);history.append([step,err])
            if err<best:
                best=err;beststep=step
                torch.save(net.state_dict(),base.with_suffix('.part'));base.with_suffix('.part').replace(base.with_suffix('.pt'))
        if step==steps:break
        rows=[train[i] for i in rng.integers(len(train),size=24)]
        loss,_=net(ds.batch(ds.window(rows,rng)),kind)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    net.load_state_dict(torch.load(base.with_suffix('.pt'),weights_only=True))
    ev=evaluate(net,ds,test,kind);toks=ev.pop('tokens');memory=ev.pop('contexts')
    # Same task, different demonstration; closest sum of start and final XYZ distances.
    ids=np.arange(len(test));donors=np.empty(len(test),int)
    for i in ids:
        candidates=ids[(test[:,2]==test[i,2])&(test[:,3]!=test[i,3])]
        dist=np.linalg.norm(ev['start'][candidates]-ev['start'][i],axis=1)+np.linalg.norm(ev['end'][candidates]-ev['end'][i],axis=1)
        donors[i]=candidates[np.argmin(dist)]
    swapped=[];matched_half=[];reversed_token=[]
    with torch.no_grad():
        for k in range(0,len(test),32):
            sl=ids[k:k+32];own=toks[sl].float().cuda();take=toks[donors[sl]].float().cuda()
            h=memory[sl].float().cuda();cut=native_array(ev['cut'][sl]).long().cuda()[:,None];ref=native_array(ev['target'][sl]).cuda()
            def err(tok):return (net.trajectories(own,h,cut,donor=tok)[:,0]-ref).abs().mean((-2,-1)).cpu().numpy()
            swapped.append(err(take));matched_half.append(err(own))
            # Reverse the active prefix of each token, preserving that segment's command multiset.
            rev=own.clone()
            for j,m in enumerate(cut[:,0].tolist()):
                rev[j,0,:m]=own[j,0,:m].flip(0);rev[j,m,:TOTAL-m]=own[j,m,:TOTAL-m].flip(0)
            reversed_token.append(err(rev))
    ev['swapped']=np.concatenate(swapped);ev['identity_fp16']=np.concatenate(matched_half);ev['reverse']=np.concatenate(reversed_token)
    ev['donor']=donors;ev['index']=test;ev['donor_mm']=np.linalg.norm(ev['end']-ev['end'][donors],axis=1)*1000
    ev['donor_start_mm']=np.linalg.norm(ev['start']-ev['start'][donors],axis=1)*1000
    ev['order_distance']=np.abs(ev['target']-ev['target'][donors]).mean((1,2))
    del ev['target']
    with base.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**ev)
    base.with_suffix('.tmp').replace(base.with_suffix('.npz'))
    meta=dict(seed=seed,kind=kind,regime=regime,train_episodes=len(train),train_tasks=sorted({v['task'] for v in train}),
        validation_episodes=len(val),test_episodes=len(set(test[:,3])),steps=steps,seconds=time.monotonic()-stamp,
        calibration=float(net.threshold),best=beststep,val_trace=history,weight_sha=digest(base.with_suffix('.pt')))
    base.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print(base.name,round(ev['error'].mean(),5),round(meta['seconds'],1),'seconds',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--assets',type=Path,default=Path('/workspace/aktok'));ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args();a.root.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1)
    ds=Episodes(a.assets)
    if a.smoke:fit(ds,a.root,'quarter','geometry',11,2)
    else:
        for regime in ('full','quarter'):
            for seed in SEEDS:
                for kind in KINDS:
                    if not (a.root/f'{regime}_{kind}_{seed}.json').is_file():fit(ds,a.root,regime,kind,seed,a.steps)
