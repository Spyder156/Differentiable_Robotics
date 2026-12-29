"""Fit spatial attention to demonstrated correction or the returns of both source futures."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from correspondence import features, predict_numpy


class Matcher(nn.Module):
    def __init__(self, X):
        super().__init__()
        self.register_buffer("center",X.mean((0,1)))
        self.register_buffer("scale",X.std((0,1)).clamp_min(.1))
        self.key=nn.Linear(X.shape[-1],48)
        self.read=nn.Linear(48,1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.sharpness=nn.Parameter(torch.tensor(-1.6))

    def forward(self,X,cost,grid):
        h=torch.tanh(self.key((X-self.center)/self.scale))
        w=torch.softmax(-.5*X[:,:,2]+self.read(h).squeeze(-1),dim=-1)
        radius=torch.linalg.vector_norm(grid[:,:,:2],dim=-1)
        temperature=10+155*self.sharpness.sigmoid()
        scores=-temperature*(w[:,None,:]@cost).squeeze(1)-.5*(radius/.12).square()
        scores=scores.masked_fill(radius>.18,-1e4)
        logp=scores.log_softmax(-1)
        shift=(logp.exp()[:,:,None]*grid).sum(1)
        return logp,shift,w

    def export(self):
        return {k:v.detach().cpu().numpy() for k,v in dict(center=self.center,scale=self.scale,
            w1=self.key.weight,b1=self.key.bias,w2=self.read.weight.flatten(),b2=self.read.bias,
            temperature=10+155*self.sharpness.sigmoid()).items()}


def prepare(root,spec):
    raw={k:[] for k in ("X","cost","grid","target","teacher","base","id")}
    for r in spec["train"]:
        key=r["id"]
        with np.load(root/"inputs/recovery/refs"/(r["task_name"]+".npz")) as ref, np.load(root/"train"/(key+"_observation.npz")) as obs:
            x,c,g=features(ref["img"],obs["image"],ref["q"][int(ref["grasp"]),:3],ref["K"],ref["E"])
        raw["X"].append(x);raw["cost"].append(c);raw["grid"].append(g);raw["id"].append(key)
        with np.load(root/"train"/(key+"_annotated.npz")) as t, np.load(root/"train"/(key+"_zero.npz")) as z:
            assert str(t["prefix"])==str(z["prefix"]) and str(t["initial"])==str(z["initial"])
            raw["target"].append(t["offset"]);raw["teacher"].append(bool(t["success"]));raw["base"].append(bool(z["success"]))
    return {k:np.asarray(v) for k,v in raw.items()}


def main(root):
    spec=json.loads((root/"protocol.json").read_text())
    data=prepare(root,spec)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.16)
    X,C,G,target=[torch.tensor(data[k],device="cuda",dtype=torch.float32)for k in ("X","cost","grid","target")]
    teacher=torch.tensor(data["teacher"],device="cuda");base=torch.tensor(data["base"],device="cuda")
    distance=((G-target[:,None])**2).sum(-1);distance0=(G**2).sum(-1)
    valid=(G[:,:,:2]**2).sum(-1)<=.18**2
    # Reward mass inside a 12 mm neighborhood of either known successful physical control.
    kernel=(-distance/(2*.012**2)).exp()*valid
    kernel0=(-distance0/(2*.012**2)).exp()*valid
    weights={};report=dict(n=len(X),teacher_only=int((teacher&~base).sum()),unshifted_only=int((base&~teacher).sum()),
                           both=int((teacher&base).sum()),neither=int((~teacher&~base).sum()),fits={})
    for rule in ("imitation","return_weighted"):
        support=torch.arange(len(X),device="cuda") if rule=="imitation" else (teacher|base).nonzero().flatten()
        for seed in (11,22,33):
            torch.manual_seed(seed);model=Matcher(X).cuda()
            optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
            rng=np.random.default_rng(7126+seed)
            for step in range(400):
                idx=support[torch.as_tensor(rng.integers(0,len(support),32),device="cuda")]
                logp,pred,w=model(X[idx],C[idx],G[idx])
                allow=kernel[idx] if rule=="imitation" else torch.maximum(kernel[idx]*teacher[idx,None],kernel0[idx]*base[idx,None])
                mass=(logp.exp()*allow).sum(1)
                l1teacher=(pred-target[idx]).abs().sum(-1)
                if rule=="imitation":position=l1teacher
                else:position=torch.minimum(l1teacher.masked_fill(~teacher[idx],10),pred.abs().sum(-1).masked_fill(~base[idx],10))
                loss=-mass.clamp_min(1e-12).log().mean()+4*position.mean()
                optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);optim.step()
            with torch.no_grad():
                _,pred,w=model(X,C,G)
                params=model.export()
                err=[]
                for j in (0,len(X)//2,len(X)-1):
                    d,ww=predict_numpy(data["X"][j],data["cost"][j],data["grid"][j],rule,params)
                    err.append(max(np.abs(d-pred[j].cpu().numpy()).max(),np.abs(ww-w[j].cpu().numpy()).max()))
                assert max(err)<1e-4
                prefix=f"{rule}_{seed}_"
                weights.update({prefix+k:v for k,v in params.items()})
                report["fits"][prefix]=dict(source_examples=len(support),source_teacher_mae_mm=float((pred-target).norm(dim=1).mean()*1000),
                      training_loss=float(loss),numpy_max_error=float(max(err)),temperature=float(params["temperature"]))
    with (root/"fits.partial").open("wb") as f:np.savez(f,**weights)
    (root/"fits.partial").replace(root/"fits.npz")
    report["sha256"]=hashlib.sha256((root/"fits.npz").read_bytes()).hexdigest()
    report["protocol_sha256"]=hashlib.sha256((root/"protocol.json").read_bytes()).hexdigest()
    (root/"fit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]))
