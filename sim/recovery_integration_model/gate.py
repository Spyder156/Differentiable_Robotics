"""Plan-conditioned causal timing for exact three-branch physical returns."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


KINDS=("signed","direct","age","blind_signed")
FAMILIES={"act_query":("early_refresh","late_refresh"),"reference_retry":("early_retry","late_retry")}
SEEDS=(11,22,33)


def file_hash(path):
    with path.open("rb")as file:return hashlib.file_digest(file,"sha256").hexdigest()


def load_data(path):
    with np.load(path)as z:return dict(z)


def turn(h):
    return F.normalize(h[:,-1]-h[:,-5],dim=-1,eps=1e-8)-F.normalize(h[:,-5]-h[:,0],dim=-1,eps=1e-8)


def calibration(data):
    avail=data["available"].reshape(-1)
    h=torch.as_tensor(data["emission"].reshape(-1,9,192)[avail],dtype=torch.float64)
    goal=torch.as_tensor(data["language"],dtype=torch.float64)
    hm=h.mean((0,1));hs=h.std((0,1),unbiased=False).clamp_min(.03)
    gm=goal.mean(0);gs=goal.std(0,unbiased=False).clamp_min(.01)
    h=(h-hm)/hs
    k=turn(h);_,coef=torch.linalg.eigh(k@k.T);ref=F.normalize(k.T@coef[:,-1],dim=0)
    if (k.mean(0)@ref)<0:ref=-ref
    def moments(x):return torch.stack([torch.quantile(x,.5),x.std(unbiased=False).clamp_min(.005)])
    return {key:v.float() for key,v in dict(hm=hm,hs=hs,gm=gm,gs=gs,ref=ref,
                              angle=moments(k@ref),current=moments(h[:,-1]@ref)).items()}


class Gate(nn.Module):
    def __init__(self,kind,norm):
        super().__init__();self.kind=kind
        for k,v in norm.items():self.register_buffer(k,v.clone())
        if kind=="age":
            self.age_only=nn.Sequential(nn.Linear(9,16),nn.Tanh(),nn.Linear(16,1))
            return
        self.proposal=nn.Sequential(nn.Linear(20*9,64),nn.LayerNorm(64),nn.GELU())
        self.history=nn.Linear(192,64);self.goal=nn.Linear(512,64);self.age_input=nn.Linear(1,64)
        self.position=nn.Parameter(torch.randn(9,64)*.02)
        self.attention=nn.TransformerEncoderLayer(64,4,128,dropout=0,batch_first=True,norm_first=True)
        self.write_back=nn.Linear(64,192);nn.init.zeros_(self.write_back.weight);nn.init.zeros_(self.write_back.bias)
        self.gain=nn.Parameter(torch.zeros(192));self.bias=nn.Parameter(torch.zeros(()))
        self.register_buffer("mask",torch.triu(torch.ones(9,9,dtype=torch.bool),1))

    def surface(self,emission,queue,age,language):
        h=(emission-self.hm)/self.hs
        if self.kind=="blind_signed":queue=torch.cat((torch.zeros_like(queue[...,:7]),queue[...,7:]),dim=-1)
        q=self.proposal(queue.flatten(2));g=self.goal((language-self.gm)/self.gs)[:,None]
        code=self.history(h)+q+g+self.age_input(age[...,None]/20)+self.position
        return h+.2*self.write_back(self.attention(code,src_mask=self.mask))

    def forward(self,emission,queue,age,language):
        if self.kind=="age":return torch.tanh(self.age_only(age/20).squeeze(-1))
        h=self.surface(emission,queue,age,language)
        if self.kind=="direct":
            value=h[:,-1]@(self.ref+self.gain)+self.bias;limits=self.current
        else:
            t=torch.linspace(0,1,9,device=h.device)
            h=h*(1+.5*self.gain.tanh())+self.bias*t[None,:,None]*self.ref[None,None]
            value=turn(h)@self.ref;limits=self.angle
        return torch.tanh((value-limits[0])/limits[1])


def inputs(data,device):
    n=len(data["ids"])
    h=torch.as_tensor(data["emission"].reshape(n*2,9,192),device=device).float()
    q=torch.as_tensor(data["queue"].reshape(n*2,9,20,9),device=device).float()
    age=torch.as_tensor(data["age"].reshape(n*2,9),device=device).float()
    lang=torch.as_tensor(data["language"],device=device).float().repeat_interleave(2,0)
    available=torch.as_tensor(data["available"],device=device)
    return (h,q,age,lang),available


def expected(value,reward,available):
    p=(3*value).sigmoid()*available
    e,l=p.unbind(1);re,rl,rc=reward.unbind(1)
    return e*re+(1-e)*(l*rl+(1-l)*rc)


def hard(value,available):
    e=(value[:,0]>0)&available[:,0];l=(~e)&(value[:,1]>0)&available[:,1]
    return e,l


def fit(root):
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(.35)
    data=load_data(root/"source_features.npz");ids=data["ids"].tolist();assert len(set(ids))==60
    manifest=json.loads((root/"source_manifest.json").read_text());assert set(ids)==set(manifest["returns"])
    norm=calibration(data);xs,available=inputs(data,"cuda");models={};report={}
    for family,actions in FAMILIES.items():
        reward=torch.tensor([[manifest["returns"][i][a]for a in (*actions,"carry")]for i in ids],device="cuda").float()
        models[family]={};report[family]={}
        for k in KINDS:
            models[family][k]=[]
            audits=[];val=[]
            for seed in SEEDS:
                torch.manual_seed(seed);m=Gate(k,norm).cuda().train()
                opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.01)
                draws=np.random.default_rng(seed+9203).integers(0,len(ids),(300,24))
                for step,b in enumerate(draws):
                    ix=torch.as_tensor(b,device="cuda");both=torch.stack((2*ix,2*ix+1),1).flatten()
                    v=m(*(a[both]for a in xs)).reshape(-1,2)
                    if step==9:v.retain_grad()
                    loss=-expected(v,reward[ix],available[ix]).mean()
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if step==9:
                        grad=float(m.age_only[0].weight.grad.norm()) if k=="age" else float(m.history.weight.grad.norm())
                        with torch.no_grad():
                            a=available[ix].float();p=(3*v).sigmoid();pe,pl=(p*a).unbind(1)
                            re,rl,rc=reward[ix].unbind(1);future=pl*rl+(1-pl)*rc
                            target_gradient=torch.stack((re-future,(1-pe)*(rl-rc)),1)
                            analytic=-3*p*(1-p)*a*target_gradient/len(ix)
                            error=float((v.grad-analytic).abs().max());assert error<2e-7
                            split_credit=dict(early_abs_sum=float(v.grad[:,0].abs().sum()),late_abs_sum=float(v.grad[:,1].abs().sum()),
                                 analytic_max_error=error,write_back_gradient=float(m.write_back.weight.grad.norm()) if k!="age" else None)
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                m.eval()
                with torch.no_grad():
                    v=m(*xs).reshape(-1,2);e,l=hard(v,available)
                    achieved=torch.where(e,reward[:,0],torch.where(l,reward[:,1],reward[:,2]))
                    original=float(expected(v,reward,available).mean())
                    if k!="age":
                        altered=xs[0].clone();altered[:,5:]=altered[:,5:].flip(1)
                        leak=float((m.surface(*xs)[:,:5]-m.surface(altered,*xs[1:])[:,:5]).abs().max())
                        assert leak<2e-6
                    else:leak=0.
                    val.append(v.cpu())
                    audits.append(dict(seed=seed,parameters=sum(p.numel()for p in m.parameters()),training_goals=int(achieved.sum()),
                                calls=[int(e.sum()),int(l.sum())],source_expected_return=original,gradient_at_step10=grad,
                                early_late_credit_at_step10=split_credit,
                                future_to_prefix_max=leak,schedule=hashlib.sha256(draws.tobytes()).hexdigest()))
                models[family][k].append(m.cpu().state_dict())
            av=available.cpu();e,l=hard(torch.stack(val).mean(0),av)
            rate_early=float(e.float().sum()/av[:,0].sum().clamp_min(1))
            rate_late=float(l.float().sum()/((~e)&av[:,1]).sum().clamp_min(1))
            report[family][k]=dict(fits=audits,source_early_rate=rate_early,source_conditional_late_rate=rate_late)
        report[family]["source_outcome_counts"]=dict(early_only=int(((reward[:,0]==1)&(reward[:,1]==0)&(reward[:,2]==0)).sum()),
            late_only=int(((reward[:,1]==1)&(reward[:,0]==0)&(reward[:,2]==0)).sum()),always_carry=int(reward[:,2].sum()),
            always_early=int(reward[:,0].sum()),always_late=int(reward[:,1].sum()),nonconstant=int((reward.max(1).values>reward.min(1).values).sum()))
    torch.save(dict(norm=norm,models=models,source_rates={f:(report[f]["signed"]["source_early_rate"],report[f]["signed"]["source_conditional_late_rate"])for f in FAMILIES}),root/"gates.pt")
    report.update(source_ids=ids,source_features=file_hash(root/"source_features.npz"),source_manifest=file_hash(root/"source_manifest.json"),
                  source_available=available.sum(0).cpu().tolist(),actor_sha=manifest.get("actor_sha"),model_sha=file_hash(root/"gates.pt"))
    (root/"gate_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))


def predict(root):
    pack=torch.load(root/"gates.pt",map_location="cpu",weights_only=True)
    data=load_data(root/"test_features.npz");ids=data["ids"].tolist();assert len(set(ids))==90
    xs,av=inputs(data,"cpu");torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    rows=[dict(id=k,available=dict(early=bool(a[0]),late=bool(a[1])))for k,a in zip(ids,av.tolist())]
    with torch.no_grad():
        for family,arms in FAMILIES.items():
            for row in rows:row[family]={}
            for k in KINDS:
                v=[]
                for state in pack["models"][family][k]:
                    m=Gate(k,pack["norm"]).eval();m.load_state_dict(state);v.append(m(*xs).reshape(-1,2))
                per=torch.stack(v);value=per.mean(0);e,l=hard(value,av)
                for i,row in enumerate(rows):
                    row[family][k]=dict(early_utility=float(value[i,0]),late_utility=float(value[i,1]),
                        per_seed=dict(early=per[:,i,0].tolist(),late=per[:,i,1].tolist()),
                        choice=arms[0] if e[i] else arms[1] if l[i] else "carry")
            pe,pl=pack["source_rates"][family]
            for i,row in enumerate(rows):
                digest=hashlib.sha256(("recovery-integration|"+family+"|"+row["id"]).encode()).digest()
                rng=np.random.default_rng(int.from_bytes(digest[:8],"little"));u,v=rng.random(2)
                row[family]["source_random"]=dict(early_probability=pe,conditional_late_probability=pl,
                    choice=arms[0] if av[i,0] and u<pe else arms[1] if av[i,1] and v<pl else "carry")
    (root/"test_decisions.json").write_text(json.dumps(dict(rows=rows,fit_seeds=SEEDS,source_weights=file_hash(root/"gates.pt"),test_features=file_hash(root/"test_features.npz")),indent=2,allow_nan=False))


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("root",type=Path);arg.add_argument("mode",choices=("fit","predict"));a=arg.parse_args()
    (fit if a.mode=="fit" else predict)(a.root)
