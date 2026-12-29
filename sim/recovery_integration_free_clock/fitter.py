"""Five-opportunity competing-risk ACT credit from source-only native terminal outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gate import Gate,SEEDS,file_hash,turn


TICKS=(15,35,55,75,95)
MODES=("signed","direct")
BRANCHES=("carry",)+tuple(f"tick_{t}"for t in TICKS)


def normalizers(data):
    keep=torch.from_numpy(data["available"].reshape(-1)).bool()
    h=torch.from_numpy(data["emission"].reshape(-1,9,192)).double()[keep]
    g=torch.from_numpy(data["language"]).double()
    hm=h.mean((0,1));hs=h.std((0,1),unbiased=False).clamp_min(.03)
    gm=g.mean(0);gs=g.std(0,unbiased=False).clamp_min(.01)
    path=(h-hm)/hs;k=turn(path)
    _,v=torch.linalg.eigh(k@k.T);ref=F.normalize(k.T@v[:,-1],dim=0)
    if (k.mean(0)@ref)<0:ref=-ref
    def scale(x):return torch.stack((torch.quantile(x,.5),x.std(unbiased=False).clamp_min(.005)))
    return {name:value.float()for name,value in dict(hm=hm,hs=hs,gm=gm,gs=gs,ref=ref,
            angle=scale(k@ref),current=scale(path[:,-1]@ref)).items()}


def tensors(data,device):
    n=len(data["ids"])
    def t(k):return torch.from_numpy(data[k]).to(device).float()
    x=(t("emission").reshape(n*5,9,192),t("queue").reshape(n*5,9,20,9),
       t("age").reshape(n*5,9),t("language").repeat_interleave(5,0))
    return x,torch.from_numpy(data["available"]).bool().to(device)


def expected(v,available,goals):
    p=(3*v).sigmoid()*available
    future=goals[:,0]
    for i in range(4,-1,-1):
        future=p[:,i]*goals[:,i+1]+(1-p[:,i])*future
    return future


def logit_gradient(v,av,reward):
    p=(3*v).sigmoid();actual=p*av
    future=reward[:,0];adv=[]
    for i in range(4,-1,-1):
        adv.append(reward[:,i+1]-future)
        future=actual[:,i]*reward[:,i+1]+(1-actual[:,i])*future
    values=torch.stack(adv[::-1],1)
    prior=torch.cat((torch.ones_like(actual[:,:1]),(1-actual[:,:-1]).cumprod(1)),1)
    return -3*p*(1-p)*av*prior*values/len(v)


def choices(values,available):
    take=(values>0)&available
    # Zero is carry; source and target have exactly the same chronological tick order.
    return torch.where(take.any(1),take.int().argmax(1)+1,0)


def read(root,name):
    with np.load(root/(name+"_features.npz"))as f:
        return dict(f)


def fit(root):
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.17);torch.backends.mha.set_fastpath_enabled(False)
    data=read(root,"source");ids=data["ids"].tolist();assert len(ids)==len(set(ids))==12
    src=json.loads((root/"source_rewards.json").read_text());assert set(ids)==set(src)
    goals=torch.tensor([[src[uid][branch]for branch in BRANCHES]for uid in ids],device="cuda").float()
    x,av=tensors(data,"cuda");norm=normalizers(data);weights={};audit={}
    expanded=goals.clone()
    expanded[:,1:]=torch.where(av,goals[:,1:],goals[:,:1])
    const_out=expanded.sum(0).long().tolist();calls=[0]+av.sum(0).tolist()
    const=min(range(6),key=lambda j:(-const_out[j],calls[j],j));indices=torch.arange(12,device="cuda")
    for method in MODES:
        weights[method]=[];audit[method]=[]
        for seed in SEEDS:
            torch.manual_seed(seed);model=Gate(method,norm).cuda().train();opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.01)
            draws=np.random.default_rng(seed+9203).integers(0,12,(300,24));offset=torch.arange(5,device="cuda")
            gradients=[]
            for step,rows in enumerate(draws):
                ix=torch.as_tensor(rows,device="cuda");sl=(5*ix[:,None]+offset).flatten()
                score=model(*(array[sl]for array in x)).reshape(-1,5)
                if step in (9,299):score.retain_grad()
                loss=-expected(score,av[ix],goals[ix]).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                if step in (9,299):
                    with torch.no_grad():
                        err=float((score.grad-logit_gradient(score,av[ix],goals[ix])).abs().max())
                        assert err<2e-7
                        gradients.append(dict(update=step+1,absolute_by_time=score.grad.abs().sum(0).tolist(),
                            mixer=float(model.write_back.weight.grad.norm()),analytical_error=err))
                torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            model.eval()
            with torch.no_grad():
                score=model(*x).reshape(12,5);indices_chosen=choices(score,av)
                scores=goals[indices,indices_chosen]
                altered=x[0].clone();altered[:,5:]=altered[:,5:].flip(1)
                leak=float((model.surface(*x)[:,:5]-model.surface(altered,*x[1:])[:,:5]).abs().max());assert leak<2e-6
            audit[method].append(dict(seed=seed,parameters=sum(p.numel()for p in model.parameters()),
                    source_goals=int(scores.sum()),source_choices=indices_chosen.tolist(),credit=gradients,
                    future_to_prefix_max=leak,schedule_hash=hashlib.sha256(draws.tobytes()).hexdigest()))
            weights[method].append({n:v.detach().cpu()for n,v in model.state_dict().items()})
    torch.save(dict(norm=norm,models={"phase_grid":weights},constant=const,ticks=TICKS),root/"gates.pt")
    audit.update(source_ids=ids,source_constant=BRANCHES[const],source_constant_payoffs=const_out,
                 source_calls_by_static_action=calls,source_oracle=int(expanded.max(1).values.sum()),
                 source_cases_with_varying_payoff=int((expanded.max(1).values!=expanded.min(1).values).sum()),
                 source_features=file_hash(root/"source_features.npz"),source_rewards=file_hash(root/"source_rewards.json"))
    (root/"training_audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False))


def predict(root):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    data=read(root,"test");ids=data["ids"].tolist();assert len(ids)==len(set(ids))==18
    x,av=tensors(data,"cpu");ck=torch.load(root/"gates.pt",map_location="cpu",weights_only=True)
    rows=[dict(id=id,available=mask,methods={})for id,mask in zip(ids,av.tolist())]
    with torch.no_grad():
        for name in MODES:
            sv=[]
            for state in ck["models"]["phase_grid"][name]:
                m=Gate(name,ck["norm"]).eval();m.load_state_dict(state);sv.append(m(*x).reshape(-1,5))
            per=torch.stack(sv);ensemble=per.mean(0);action=choices(ensemble,av)
            single=[choices(v,av)for v in per]
            for i,r in enumerate(rows):
                r["methods"][name]=dict(scores=ensemble[i].tolist(),per_seed=per[:,i].tolist(),choice=BRANCHES[int(action[i])],
                          per_seed_choices=[BRANCHES[int(v[i])]for v in single])
    c=int(ck["constant"])
    for r in rows:
        r["methods"]["source_constant"]=dict(source_choice=BRANCHES[c],choice=BRANCHES[c]if c==0 or r["available"][c-1]else "carry")
    (root/"test_decisions.json").write_text(json.dumps(dict(ticks=TICKS,rows=rows,weights_sha256=file_hash(root/"gates.pt")),indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["fit","predict"]);a=p.parse_args()
    (fit if a.mode=="fit"else predict)(a.root)
