"""Fit matched product states with or without explicit, learned action-conditioned prediction error."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from product_model import Product,Readout
from streams import digest,write,wait
from data import Dataset

ARMS=("static","literal","ordinary","innovation");SEEDS=(11,22,33);STEPS=2000

def hub(a,b):return F.smooth_l1_loss(a,b,beta=.5)

def branch(ds,model,head,idx,h,view):
    w=ds.fork_batch(idx,h,view,True);x=w["x"];b,k,t,n,d=x.shape
    def flatten(v):return v.reshape(b*k,*v.shape[2:])
    z=model(flatten(x),flatten(w["u"]),flatten(w["mask"]),flatten(w["sec"])).reshape(b,k,t,n,64)
    y=head.inverse(z[:,:,-2],z[:,:,-1]);q=w["delta_q"]
    klass=torch.arange(k,device=x.device).expand(b,k)
    measured=hub(y[:,:,7:],q/ds.p_scale);cls=F.cross_entropy(y[:,:,:7].flatten(0,1),klass.flatten())
    if model.method in ("ordinary","innovation"):
        # Future RGB never reaches the prior. Its delta for tick t is a function of preceding
        # camera frames and the proposed t-1 to t action path only.
        actual_mask=w["mask"].clone();actual_mask[:,:,-1]=w["fm"]
        u=w["u"].clone();u[:,:,-1]=w["fa"]
        expected=model.anticipate(flatten(x),flatten(u),flatten(actual_mask),flatten(w["sec"])).reshape(b,k,t,n,d)[:,:,-1]
        prior=hub((expected-(x[:,:,-1]-x[:,:,-2]))/ds.dvec[2 if h==4 else 3],torch.zeros_like(expected))
    else:prior=x.new_tensor(0.)
    return measured+.30*cls+.23*prior,dict(mm=((y[:,:,7:]*ds.p_scale-q)*1000).norm(dim=-1).mean(),class_acc=(y[:,:,:7].argmax(-1)==klass).float().mean(),prior=prior)

def imitation(ds,model,head,w):
    x,u,ms,t=w["x"],w["u"],w["mask"],w["sec"];z,pred=model.encode(x,u,ms,t)
    assert torch.equal(x,z[:,:,:,:32])
    y=head.action(z[:,-1]);a=w["action"];motor=hub(y[:,:6],(a[:,:6]-ds.amu)/ds.asd)
    ce=F.binary_cross_entropy_with_logits(y[:,6],(a[:,6]>=0).float());event=F.cross_entropy(y[:,7:],w["event"],weight=x.new_tensor([1.,2.5,2.5]))
    if model.method in ("ordinary","innovation"):
        scale=ds.dvec[1];delta=x[:,1:]-x[:,:-1];prior=hub((pred[:,1:]-delta)/scale,torch.zeros_like(delta))
    else:prior=x.new_tensor(0.)
    return motor+.35*ce+.20*event+.22*prior,dict(arm=(y[:,:6]*ds.asd+ds.amu-a[:,:6]).abs().mean(),prior=prior)

@torch.inference_mode()
def validate(ds,model,h):
    rng=np.random.default_rng(29404);stat=[]
    for i in range(9):
        samples=ds.sample_indices(rng,"calibration",32);w=ds.batch(*samples);_,a=imitation(ds,model,h,w)
        idx=rng.choice(ds.fork_groups["validation"],8,replace=False);_,b=branch(ds,model,h,idx,4 if i%2 else 8,0);stat.append([float(a["arm"]),float(b["mm"]),float(b["class_acc"])])
    vec=np.mean(stat,0);return dict(arm=vec[0],native_mm=vec[1],klass=vec[2],criterion=vec[0]+.025*vec[1]+.3*(1-vec[2]))

def fit(root,ds,seed,method,steps):
    base=root/"results/product/models";base.mkdir(exist_ok=True);tag=f"{method}_{seed}";dest=base/(tag+".json")
    if dest.exists():return
    torch.manual_seed(seed);m=Product(method).cuda();torch.manual_seed(777+seed);head=Readout().cuda()
    optimizer=torch.optim.AdamW([*m.parameters(),*head.parameters()],lr=.0003,weight_decay=.005)
    start=time.monotonic();rng=np.random.default_rng(seed+55432);history=[];best=float("inf")
    for step in range(1,steps+1):
        w=ds.batch(*ds.sample_indices(rng,"train",32,enrich=True))
        if rng.uniform()<.3:w["mask"].zero_()
        loss,_=imitation(ds,m,head,w)
        if step%2==0:
            ix=rng.choice(ds.fork_groups["train"],5,replace=False);h=int(rng.choice([4,8]));v=int(rng.integers(2));extra,_=branch(ds,m,head,ix,h,v);loss+=.65*extra
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(head.parameters()),2);optimizer.step()
        if step not in {1,400,1000,steps}:continue
        scores=validate(ds,m,head);history.append(dict(step=step,metrics=scores,seconds=round(time.monotonic()-start,1)))
        p=base/(tag+".pt")
        if scores["criterion"]<best:
            best=scores["criterion"];chosen=step;tmp=p.with_suffix(".partial");torch.save(dict(m=m.state_dict(),h=head.state_dict(),method=method,seed=seed,step=step),tmp);tmp.replace(p)
        print(tag,step,round(best,4),flush=True)
    write(dest,dict(sha=digest(p),chosen=chosen,history=history,readout_width=64,parameters=sum(p.numel() for p in m.parameters()),source=digest(root/"results/product/train_lock.json")))
def run(root):
    ds=Dataset(root);p=root/"results/product/train_lock.json"
    record=dict(original_source=digest(root/"results/source_lock.json"),new_cohort=digest(root/"results/product/protocol.json"),steps=STEPS,seeds=list(SEEDS),methods=list(ARMS),code={k:digest(root/"code"/k) for k in ("product_model.py","product_train.py")},test_labels_in_source=False,
                losses="Source demo normalized motor, signed switch, one-step conditional prior residual across real intervals; measured branch inverse and action class; candidate branch prediction with correct source actions. Exact retention of the original first 32 coordinates asserted every batch. Static/literal freeze only the camera feature computation; ordinary and innovation have identical trainable parameter count and all supervision.")
    if p.exists():assert json.loads(p.read_text())==record
    else:write(p,record)
    for seed in SEEDS:
        for method in ARMS:fit(root,ds,seed,method,STEPS)
    write(root/"results/product/frozen.json",dict(models={f"{m}_{s}":digest(root/"results/product/models"/f"{m}_{s}.pt") for s in SEEDS for m in ARMS},source=digest(p)))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
