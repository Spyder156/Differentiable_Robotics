"""Train zero-initialized low-rank updates to π's velocity projection with causal mixed tokens."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

AGES=(0,6,8,10)
HISTORY=np.array([[0,1,2],[3,4,5],[4,5,6],[5,6,7]])


class Adapter(nn.Module):
    def __init__(self,dim,hidden,mean,std,qmean,qstd):
        super().__init__()
        self.register_buffer("mean",mean)
        self.register_buffer("std",std)
        self.register_buffer("qmean",qmean)
        self.register_buffer("qstd",qstd)
        self.views=nn.ModuleList(nn.Linear(dim,96) for _ in range(3))
        self.state=nn.Linear(8,96)
        self.pos=nn.Parameter(torch.randn(3,96)*.01)
        self.mixer=nn.TransformerEncoderLayer(96,4,192,dropout=0,batch_first=True,norm_first=True)
        self.register_buffer("mask",torch.triu(torch.ones(3,3,dtype=torch.bool),diagonal=1))
        self.condition=nn.Linear(96,16)
        self.left=nn.Parameter(torch.randn(hidden,16)*.005)
        self.right=nn.Parameter(torch.zeros(16,7))
        self.direction=nn.Parameter(torch.zeros(96))
        self.bias=nn.Parameter(torch.zeros(()))
        self.clock=nn.Parameter(torch.zeros(()))

    def mix(self,views,q):
        x=(views-self.mean)/self.std
        tokens=self.state((q-self.qmean)/self.qstd)+self.pos
        for i,project in enumerate(self.views):
            tokens=tokens+project(x[:,:,i])
        return self.mixer(tokens,src_mask=self.mask)

    def logit(self,z,age,mode):
        if mode=="turn":
            before=F.normalize(z[:,1]-z[:,0],dim=-1,eps=1e-6)
            after=F.normalize(z[:,2]-z[:,1],dim=-1,eps=1e-6)
            value=torch.linalg.vector_norm((after-before)*torch.exp(.5*torch.tanh(self.direction)),dim=-1)-1
        else:
            value=(F.layer_norm(z[:,-1],(96,))*self.direction).sum(-1)/96**.5
        return 3*value+self.bias+self.clock*(age-8)/2

    def evaluate(self,views,q,hidden,native,target,mode):
        n=len(q)
        z=self.mix(views.flatten(0,1),q.flatten(0,1))
        context=self.condition(z[:,-1]).reshape(n,4,1,16)
        velocity=native[...,:7]+(hidden@self.left+context)@self.right
        errors=(velocity-target[...,:7]).square().mean(-1)
        if mode=="fixed":
            probs=errors.new_tensor([0.,1.,0.]).expand(n,-1)
        else:
            path=z.reshape(n,4,3,96)
            first=self.logit(path[:,1],6,mode).sigmoid()
            second=self.logit(path[:,2],8,mode).sigmoid()
            probs=torch.stack([first,(1-first)*second,(1-first)*(1-second)],dim=1)
        choices=torch.stack([(errors[:,0,:age].sum(1)+errors[:,i,:16-age].sum(1))/16
                             for i,age in enumerate(AGES[1:],1)],dim=1)
        return errors.mean(),(choices*probs).sum(1).mean(),probs


def fit(root):
    spec=json.loads((root/"protocol.json").read_text())
    with np.load(root/"flow_features.npz") as f,np.load(root/"vision_features.npz") as v:
        views=torch.as_tensor(v["features"][:,HISTORY],device="cuda").float()
        q=torch.as_tensor(v["states"][:,HISTORY],device="cuda").float()
        native,hidden,target=[torch.as_tensor(f[k],device="cuda").float() for k in ("native","hidden","target")]
    tr=torch.tensor([i for i,r in enumerate(spec["rows"]) if r["split"]=="train"],device="cuda")
    va=torch.tensor([i for i,r in enumerate(spec["rows"]) if r["split"]=="validation"],device="cuda")
    mean=views[tr].mean((0,1,2));std=views[tr].std((0,1,2)).clamp_min(.015)
    qm=q[tr].mean((0,1,2));qs=q[tr].std((0,1,2)).clamp_min(.02)
    gen=np.random.default_rng(5211)
    batches=torch.as_tensor(gen.integers(0,len(tr),(spec["updates"],24)),device="cuda")
    summary={}
    torch.backends.mha.set_fastpath_enabled(False)
    for mode in ("fixed","direct","turn"):
        torch.manual_seed(11);torch.cuda.manual_seed_all(11)
        model=Adapter(views.shape[-1],hidden.shape[-1],mean,std,qm,qs).cuda()
        init=hashlib.sha256(b"".join(x.detach().cpu().numpy().tobytes() for x in model.parameters())).hexdigest()
        opt=torch.optim.AdamW(model.parameters(),lr=8e-5,weight_decay=.003)
        losses=[]
        def score(indices):
            return model.evaluate(views[indices],q[indices],hidden[indices],native[indices],target[indices],mode)
        for step,batch in enumerate(batches,1):
            fit_all,budget,_=score(tr[batch])
            loss=fit_all+budget
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            if step in (1,100,250,500): losses.append(float(loss.detach()))
        with torch.no_grad():
            full,budget,probs=score(va)
        record=dict(all_flow_mse=float(full),executed_flow_mse=float(budget),val_mean_prob=probs.mean(0).tolist(),
                    initial_parameters=init,loss_trace=losses,train_blocks=len(tr),validation_blocks=len(va),
                    schedule=hashlib.sha256(batches.cpu().numpy().tobytes()).hexdigest(),
                    parameters=sum(v.numel() for v in model.parameters()),changes_to_native_projection=float((model.left@model.right).norm()))
        torch.save(dict(state=model.cpu().state_dict(),dim=views.shape[-1],hidden=hidden.shape[-1]),root/(mode+".pt"))
        summary[mode]=record
        print(mode,record,flush=True)
    assert len({v["initial_parameters"] for v in summary.values()})==1
    (root/"fit.json").write_text(json.dumps(summary,indent=2)+"\n")


def load(root,mode):
    ck=torch.load(root/(mode+".pt"),map_location="cpu",weights_only=True)
    st=ck["state"]
    model=Adapter(ck["dim"],ck["hidden"],*[st[k] for k in ("mean","std","qmean","qstd")])
    model.load_state_dict(st)
    return model.eval()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    fit(parser.parse_args().folder)
