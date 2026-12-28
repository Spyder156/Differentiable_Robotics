"""Learn the causal vision gate with the unchanged motor's deterministic deployed action loss."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from gate import InnovationGate
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,x):
    t=p.with_suffix('.part');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
class Bank:
    def __init__(self,data,assets):
        start=0;self.episodes={};all_x=[];all_e=[];all_q=[];all_a=[];self.parts={};self.tasks={};self.offsets=torch.arange(-5,1,device='cuda')
        spl=json.loads((data/'design.json').read_text())['splits']
        for name in ('train','validation'):
            self.parts[name]=[];self.tasks[name]={}
            for r in spl[name]:
                with np.load(data/'episodes'/r['file'])as f:x=f['raw'];q=f['q'];a=f['a']
                n=len(a);assert x.shape==(n,17,32) and n>=10;ema=np.empty_like(x,dtype=np.float32);ema[0]=x[0]
                for i in range(1,n):ema[i]=.75*ema[i-1]+.25*x[i].astype('f')
                rid=int(r['id']);task=int(r['task']);self.episodes[rid]=(start,n,task);self.parts[name].append(rid);self.tasks[name].setdefault(task,[]).append(rid)
                start+=n;all_x.append(x);all_e.append(ema);all_q.append(q);all_a.append(a)
        self.x=torch.from_numpy(np.concatenate(all_x)).cuda();self.e=torch.from_numpy(np.concatenate(all_e)).cuda();self.q=torch.from_numpy(np.concatenate(all_q)).cuda();self.a=torch.from_numpy(np.concatenate(all_a)).cuda()
        with np.load(assets/'text_clip.npz')as f:v=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.language=torch.tensor(v,device='cuda',dtype=torch.float32)
    def sample(self,gen,n):
        tasks=sorted(self.tasks['train']);out=[]
        for task in gen.choice(tasks,n):
            rid=int(gen.choice(self.tasks['train'][int(task)]));off,l,_=self.episodes[rid];t=int(gen.integers(l-10+1));out.append((off,t,int(task)))
        return out
    def val(self):
        return [(self.episodes[i][0],int(t),self.episodes[i][2])for i in self.parts['validation']for t in np.rint(np.linspace(0,self.episodes[i][1]-10,6)[1:-1]).astype(int)]
    def frames(self,off,dt):
        idx=off+dt.clamp_min(0);prev=off+(dt-1).clamp_min(0)
        return (self.x[idx].float(),self.e[idx],self.x[prev].float(),self.q[idx],self.q[prev],self.a[prev]*(dt>0)[...,None])
    def batch(self,rows):
        point=torch.tensor(rows,device='cuda',dtype=torch.long);off=point[:,0,None];dt=point[:,1,None]+self.offsets
        # The canonical history pads with copies of the reset observation, whose previous action is zero.
        X=self.frames(off,dt);goals=self.language[point[:,2]];labels=self.a[off+point[:,1,None]+torch.arange(10,device='cuda')]
        return X,goals,labels

def objective(network,actor,X,text,actions,mode):
    x,ema,_,q,_,pr=X;g=network(*X,mode)
    z=x if mode=='one' else ema if mode=='zero' else (ema+g*(x-ema)).half().float()
    z=z.half().float()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        obs=actor.observe(z,q,pr,text);plan=actor.plan(obs)[0][:,:10]
    plan=plan.float();target=(actions[:,:,:6]-actor.am[:6])/actor.astd[:6]
    arm=F.smooth_l1_loss(plan[:,:,:6],target);grip=F.binary_cross_entropy_with_logits((plan[:,:,6]*actor.astd[6]+actor.am[6])*5.,(actions[:,:,6]>0).float())
    return .80*arm+.20*grip
@torch.no_grad()
def validate(net,actor,bank,indices,mode):
    num=0;total=0
    for i in range(0,len(indices),48):
        batch=indices[i:i+48];x,g,a=bank.batch(batch);total+=float(objective(net,actor,x,g,a,mode))*len(batch);num+=len(batch)
    return total/num
@torch.no_grad()
def mean_gate(net,bank,mode):
    total=torch.zeros(17,device='cuda');count=0
    for rid in bank.parts['validation']:
        off,n,_=bank.episodes[rid];dt=torch.arange(n,device='cuda')
        X=bank.frames(off,dt);out=net(*X,mode)[...,0];total+=out.sum(0);count+=n
    return (total/count).cpu(),count
def fit(root,data,assets):
    sys.path.insert(0,str(root/'inputs'));from policy import Actor
    out=root/'adaptive';spec=json.loads((out/'protocol.json').read_text());dst=out/'models';dst.mkdir(exist_ok=True)
    for name,h in spec['code'].items():assert digest(out/'code'/name)==h
    bank=Bank(data,assets);indices=bank.val();assert len(bank.parts['train'])==1183 and len(bank.parts['validation'])==131
    atomic(out/'source.json',dict(source_design=digest(data/'design.json'),train=1183,validation=131,train_ticks=sum(bank.episodes[i][1]for i in bank.parts['train']),validation_windows=len(indices),no_test_features_loaded=True))
    for seed in (11,22):
        orig=root/'inputs'/f'ema_{seed}.pt';actor=Actor().eval().cuda();actor.load_state_dict(torch.load(orig,map_location='cuda',weights_only=True));actor.requires_grad_(False)
        for mode in ('constant','visual','sensor'):
            p=dst/f'{mode}_{seed}.pt'
            if p.with_suffix('.json').exists():continue
            torch.manual_seed(seed);net=InnovationGate().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.003);rng=np.random.default_rng(seed*100+441);trace=[];best=float('inf');start=time.time()
            for step in range(1,951):
                X,tx,act=bank.batch(bank.sample(rng,48));loss=objective(net,actor,X,tx,act,mode);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                if step%190==0:
                    val=validate(net,actor,bank,indices,mode);trace.append([step,val]);print(seed,mode,step,round(val,6),round(time.time()-start,2),flush=True)
                    if val<best:
                        best=val;beststep=step;tmp=p.with_suffix('.part');torch.save(net.state_dict(),tmp);tmp.replace(p)
            net.load_state_dict(torch.load(p,weights_only=True,map_location='cuda'));grid=[]
            if mode=='constant':
                for mixing in (0.,.05,.10,.20,.35,.50,.75,1.):
                    with torch.no_grad():net.intercept.fill_(float(torch.logit(torch.tensor(mixing).clamp(1e-7,1-1e-7))))
                    val=validate(net,actor,bank,indices,'constant');grid.append([mixing,val])
                    if val<best:
                        best=val;beststep='source_grid';tmp=p.with_suffix('.part');torch.save(net.state_dict(),tmp);tmp.replace(p)
                net.load_state_dict(torch.load(p,weights_only=True,map_location='cuda'))
            mg,n=mean_gate(net,bank,mode)
            atomic(p.with_suffix('.json'),dict(mode=mode,seed=seed,weight=digest(p),motor=digest(orig),protocol=digest(out/'protocol.json'),best_step=beststep,source_validation=best,trace=trace,additional_scalar_grid=grid,regional_source_mean=mg.tolist(),mean_frames=n))
    (out/'fit.complete').write_text(digest(out/'source.json')+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('assets',type=Path);a=p.parse_args();fit(a.root,a.data,a.assets)
