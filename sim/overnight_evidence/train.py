"""Fit the preregistered evidence readers on source trajectories and select weights on novel initial states."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from bank import Bank,R
from observer import Observer,SPECS

GROUPS=[("causal_all","prefix_all","last_all","prefix_state","prefix_vision"),("causal_vision","last_vision","prefix_exterior","prefix_wrist","prefix_arm","prefix_fingers","prefix_command","prefix_nogoal")]
def digest(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def savejson(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(".part");tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n");tmp.replace(p)
def metrics(bank,actual,scores,threshold=.5):
    y=np.asarray(actual);s=np.asarray(scores);out=dict(n=len(y),positive=int(y.sum()),accuracy=float(np.mean((s>=threshold)==y)),brier=float(np.mean((y-s)**2)))
    out["roc_auc"]=float(roc_auc_score(y,s)) if len(set(y.tolist()))>1 else None
    out["balanced_accuracy"]=float(balanced_accuracy_score(y,s>=threshold)) if len(set(y.tolist()))>1 else None
    pairs=[]
    for a,b in bank.pairs:
        if y[a]==y[b]:continue
        v=(s[a]-s[b])*(y[a]-y[b]);pairs.append(1. if v>1e-6 else 0. if v < -1e-6 else .5)
    out["n_opposite_pairs"]=len(pairs);out["pair_concordance"]=float(np.mean(pairs)) if pairs else None
    return out
@torch.inference_mode()
def score(model,bank,event="decision",offset=0,intervention="normal",all_arrays=False):
    model.eval();ss=[];ee=[];current=[];labels=[];hh=[];oo=[]
    for m in range(0,bank.N,56):
        ids=np.arange(m,min(bank.N,m+56));end=bank.time(ids,event,offset)
        inputs,y=bank.batch(ids,end,intervention=intervention)
        with torch.autocast("cuda",torch.bfloat16):
            now,old,last,anchor=model(*inputs,keep=True)
        n=now.float().sigmoid().cpu().numpy();o=old.float().sigmoid().cpu().numpy()
        ss.extend(n[:,0]);ee.extend(o[:,0]);current.extend(n[:,1:]);labels.extend(y.cpu().numpy())
        if all_arrays:hh.extend(last.float().cpu().numpy());oo.extend(anchor.float().cpu().numpy())
    return dict(score=np.asarray(ss),old_score=np.asarray(ee),now_score=np.asarray(current),labels=np.asarray(labels),last=np.asarray(hh),old=np.asarray(oo))

def train(mode,seed,trainset,val,steps=1200,unpaired=False,directory=None):
    folder=directory if directory is not None else R/("observers_unpaired" if unpaired else "models");folder.mkdir(exist_ok=True);tag=mode+"_s"+str(seed);ck=folder/(tag+".pt");r=folder/(tag+".json")
    if r.is_file():
        assert digest(ck)==json.loads(r.read_text())["weights_sha256"];return
    torch.manual_seed(seed);np.random.seed(seed);rng=np.random.default_rng(seed);model=Observer(mode).cuda();opt=torch.optim.AdamW(model.parameters(),lr=6e-4,weight_decay=.018)
    q=trainset.data["q"];ok=torch.arange(trainset.T,device="cuda")[None]<trainset.data["length"][:,None];q=q[ok]
    model.q_mean.copy_(q.mean(0));model.q_std.copy_(q.std(0).clamp(min=.002))
    pairs=np.empty((0,2),dtype=int) if unpaired else np.asarray(trainset.pairs,dtype=int)
    if not unpaired and not len(pairs):raise ValueError("No opposite-outcome command-matched training pairs")
    best=-np.inf;log=[];start=time.time();yall=trainset.outcomes[np.arange(trainset.N),trainset.targets]
    for it in range(1,steps+1):
        model.train();bs=48
        # Half the observations are natural draws, half come from within-command, opposite-outcome pairs. No test outcomes are used.
        ids=rng.integers(trainset.N,size=bs) if unpaired else np.r_[rng.integers(trainset.N,size=24),pairs[rng.integers(len(pairs),size=12)].reshape(-1)]
        rng.shuffle(ids);qidx=trainset.targets[ids].copy()
        for j in np.flatnonzero(rng.random(bs)<.18):
            alternatives=np.delete(np.arange(trainset.nobj[ids[j]]),qidx[j])
            if len(alternatives):qidx[j]=rng.choice(alternatives)
        sel=rng.choice(5,bs,p=[.10,.20,.20,.40,.10]);g=trainset.events["ref_grasp"][ids];u=trainset.events["ref_lift"][ids];dc=trainset.events["decision"][ids]
        tick=np.where(sel==0,trainset.events["ref_close"][ids],np.where(sel==1,g+rng.integers(-5,6,bs),np.where(sel==2,u+rng.integers(-5,5,bs),np.where(sel==3,dc+rng.integers(-2,3,bs),dc+rng.integers(5,19,bs)))))
        end=trainset.index(ids,tick);inputs,y=trainset.batch(ids,end,queries=qidx)
        # Delay far beyond the longest typical reach should not dominate the measured phase.
        with torch.autocast("cuda",torch.bfloat16):
            now,old=model(*inputs)
            loss=F.binary_cross_entropy_with_logits(now[:,0],y[:,0])+.65*F.binary_cross_entropy_with_logits(old[:,0],y[:,0])+.45*F.binary_cross_entropy_with_logits(now[:,1:3],y[:,1:3])+.16*F.binary_cross_entropy_with_logits(now[:,3],y[:,3],pos_weight=torch.tensor(3.,device=y.device))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        rate=.15+.85*(1+np.cos(np.pi*it/steps))/2
        for grp in opt.param_groups:grp["lr"]=float(6e-4*rate)
        if it%200==0 or it==steps:
            a=score(model,val);y=a["labels"][:,0];v=metrics(val,y,a["score"])
            criterion=(v["roc_auc"] if v["roc_auc"] is not None else .5) if unpaired else .65*(v["pair_concordance"] if v["pair_concordance"] is not None else .5)+.35*(v["roc_auc"] if v["roc_auc"] is not None else .5)
            log.append(dict(update=it,loss=float(loss),val=v,selection=criterion))
            if criterion>best:
                best=criterion;chosen=it
                # Decision threshold is selected only on source validation, with balanced class accuracy. Separate 50% intervention threshold for physical gating.
                grid=np.linspace(.05,.95,91);threshold=float(grid[np.argmax([balanced_accuracy_score(y,a["score"]>=t) for t in grid])])
                recall_threshold=float(np.quantile(a['score'],.5));tmp=ck.with_suffix(".tmp")
                torch.save(dict(state=model.state_dict(),mode=mode,seed=seed,update=it,threshold=threshold,call50=recall_threshold),tmp);tmp.replace(ck)
    savejson(r,dict(mode=mode,seed=seed,train_rows=trainset.N,train_positive=int(yall.sum()),train_opposite_pairs=len(pairs),validation_rows=val.N,steps=steps,selected=chosen,
        unpaired=unpaired,criterion="independently sampled validation ROC AUC" if unpaired else "0.65 within-command pair concordance + 0.35 ROC AUC at registered decision, independent source validation starts",
        weights_sha256=digest(ck),protocol_sha256=digest(R/"protocol.json"),wall_sec=round(time.time()-start,1),history=log))
    print("FIT",tag,chosen,round(best,3),round(time.time()-start,1),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument("--phase",type=int,choices=(0,1));a.add_argument("--mode",choices=list(SPECS));a.add_argument("--seed",type=int);a.add_argument("--steps",type=int,default=1200);a.add_argument("--unpaired",action="store_true");x=a.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high");tr=Bank("train","cuda");val=Bank("validation","cuda")
    required=json.loads((R/"protocol.json").read_text())["counts"];assert tr.N==required["train"] and val.N==required["validation"]
    modes=[x.mode] if x.mode else list(GROUPS[x.phase]) if x.phase is not None else list(SPECS)
    for seed in ([x.seed] if x.seed else [11,22,33]):
        for m in modes:train(m,seed,tr,val,x.steps,x.unpaired)
if __name__=="__main__":main()
