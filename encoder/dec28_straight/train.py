"""Train recurrent JEPA dynamics on real aligned LIBERO camera and control episodes."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from straight_model import World,curvature,guards


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,d):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)


class Episodes:
    def __init__(self,base,rows,source='raw',device='cuda'):
        xx=[];aa=[];qq=[];starts=[];ns=[];offset=0
        for r in rows:
            with np.load(base/'episodes'/r['file']) as f:
                xx.append(f[source]);aa.append(f['a']);qq.append(f['q'])
            n=len(aa[-1]);starts.append(offset);ns.append(n);offset+=n
        self.x=torch.from_numpy(np.concatenate(xx)).to(device);self.a=torch.from_numpy(np.concatenate(aa)).to(device);self.q=torch.from_numpy(np.concatenate(qq)).to(device)
        self.starts=torch.tensor(starts,device=device);self.n=torch.tensor(ns,device=device);self.rows=rows;self.device=device

    def batch(self,rng,b,sd,stride=None):
        dev=self.device;idx=torch.randint(len(self.n),(b,),generator=rng,device=dev)
        stride=torch.where(torch.rand((b,),generator=rng,device=dev)<.5,1,4) if stride is None else torch.full((b,),stride,device=dev)
        # At frame i the action at i advances to the next observation; intermediate controls are retained.
        start=self.starts[idx]+(torch.rand((b,),generator=rng,device=dev)*(self.n[idx]-stride*6)).long()
        ticks=start[:,None]+stride[:,None]*torch.arange(7,device=dev)[None]
        indices=ticks[:,:-1,None]+torch.arange(4,device=dev)[None,None,:]
        valid=torch.arange(4,device=dev)[None,:]<stride[:,None]
        action=(self.a[indices.clamp(max=len(self.a)-1)]-sd[0])/sd[1]
        action=action*valid[:,None,:,None]
        conditioning=torch.cat([action.flatten(2),stride[:,None,None].expand(-1,6,1)/4],-1)
        return self.x[ticks].float(),conditioning


@torch.no_grad()
def validate(net,bank,sd):
    net.eval();rng=torch.Generator(device=bank.device).manual_seed(4441);metrics=[]
    for stride in [1,4]:
        records=[]
        for _ in range(20):
            x,a=bank.batch(rng,32,sd,stride);z=net.encoder(x);pred=net.predict(z,a);target=z[:,4:];persistence=z[:,3:4]
            baseline=(target-persistence).square().mean((0,2,3))
            err=(pred-target).square().mean((0,2,3))
            shuffled=(net.predict(z,a.roll(1,0))-target).square().mean()
            scene=z[:,:,0,:32];vv=scene.reshape(-1,32);ev=torch.linalg.eigvalsh(torch.cov(vv.T)).clamp_min(0)
            records.append([curvature(scene).item(),vv.std(0).mean().item(),(ev.sum().square()/ev.square().sum()).item(),*err.tolist(),*baseline.tolist(),float(shuffled-err.mean())])
        metrics.append(dict(stride=stride,mean=np.mean(records,0).tolist()))
    net.train();return metrics


def fit(root,base,steps,seeds,sizes):
    root.mkdir(exist_ok=True,parents=True)
    design=json.loads((base/'design.json').read_text());split=design['splits']
    plan=dict(source_manifest=sha(base/'design.json'),projection=sha(base/'projections.npz'),train_ids=[r['id'] for r in split['train']],validation_ids=[r['id'] for r in split['validation']],excluded_tasks=sorted({r['task'] for r in split['unseen']}),training_steps=steps,batch=32,
              loss='Predict next 3 camera latents open loop with prior 4 observations and intermediate measured motor commands. Detached target MSE; temporal regularizer 0 or .35*(1-cos adjacent velocities) on frame-local global token, same PCA anchor, variance and correlation guards for both.',schedules='Fixed step endpoints, AdamW, no target-set selection.',sources={s:sha(Path(__file__).with_name(s)) for s in ('train.py','straight_model.py','straight_runtime.py')})
    lock=root/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=plan:raise ValueError('Registration differs')
    if not lock.exists():atomic(lock,plan)
    train=Episodes(base,split['train']);valid=Episodes(base,split['validation'])
    sd=(train.a.mean(0),train.a.std(0).clamp_min(.001));folder=root/'models';folder.mkdir(exist_ok=True)
    for seed in seeds:
        for size in sizes:
            for name,weight in [('prediction',0.),('straight',.35)]:
                key=f'{size}_{name}_{seed}';dest=folder/(key+'.pt');receipt=folder/(key+'.json')
                if receipt.exists():
                    assert sha(dest)==json.loads(receipt.read_text())['sha256'];continue
                torch.manual_seed(seed);net=World(size=='large').cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.002)
                rng=torch.Generator(device='cuda').manual_seed(seed+701);history=[];t0=time.perf_counter()
                for step in range(1,steps+1):
                    x,a=train.batch(rng,32,sd);z=net.encoder(x);p=net.predict(z,a);pred=F.mse_loss(p,z[:,4:].detach())
                    geo=curvature(z[:,:,0,:32]);anch=guards(z,x);loss=pred+weight*geo+anch
                    if not torch.isfinite(loss):raise ValueError((key,step))
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                    if step in (1,100,500,1500,3000,steps):
                        val=validate(net,valid,sd)
                        history.append(dict(step=step,pred=float(pred.detach()),straightness=float(geo.detach()),guard=float(anch.detach()),val=val))
                        print(key,step,round(time.perf_counter()-t0,1),np.round(val[0]['mean'][:3],3),flush=True)
                tmp=dest.with_suffix('.part');torch.save(dict(encoder=net.encoder.state_dict(),world=net.state_dict(),large=size=='large',seed=seed,straightness_weight=weight,action_norm=sd,step=steps,protocol_sha=sha(lock)),tmp);tmp.replace(dest)
                atomic(receipt,dict(sha256=sha(dest),weights=key,training_seconds=time.perf_counter()-t0,parameters=sum(p.numel() for p in net.parameters()),encoder_parameters=sum(p.numel() for p in net.encoder.parameters()),history=history))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('--steps',type=int,default=6000);p.add_argument('--sizes',nargs='+',choices=['small','large'],default=['small','large']);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high');fit(a.root,a.base,a.steps,a.seeds,a.sizes)

