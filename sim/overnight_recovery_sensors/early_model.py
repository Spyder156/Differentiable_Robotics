"""Source-only precontact dual estimators plus secondary learned signed and direct gates."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from third_model import Surface,center_scale,load_npz,prep,sha,signed_turn


VIEWS={"exterior":("exterior",),"wrist":("wrist",),"fingers":("fingers",),
       "exterior_wrist":("exterior","wrist"),"exterior_fingers":("exterior","fingers"),
       "exterior_wrist_fingers":("exterior","wrist","fingers")}


def gram(x,s):
    n=len(s);s=s.reshape(n,-1).astype("f");x=x.reshape(len(x),-1).astype("f")
    mu=s.mean(0);s-=mu;x-=mu
    ns=np.einsum("ij,ij->i",s,s).astype("d");nx=np.einsum("ij,ij->i",x,x).astype("d")
    scale=max(float(ns.mean()),1e-10)
    return (x@s.T).astype("d")/scale,nx/scale,(s@s.T).astype("d")/scale,ns/scale


def components(x,s):
    x=x.astype("f");s=s.astype("f")
    xp=(x[...,:256],x[...,256:])if x.shape[-1]==2304 else(x,)
    sp=(s[...,:256],s[...,256:])if s.shape[-1]==2304 else(s,)
    out=[]
    for xx,ss in zip(xp,sp):
        for a,b in ((xx,ss),(xx-xx[:,:1],ss-ss[:,:1]),(np.diff(xx,axis=1),np.diff(ss,axis=1))):out.append(gram(a,b))
    return tuple(np.mean(v,axis=0)for v in zip(*out))


def rbf(pack):
    x,nx,s,ns=pack
    ds=np.maximum(ns[:,None]+ns[None,:]-2*s,0)
    off=ds[np.triu_indices(len(ns),1)];valid=off[off>1e-8]
    scale=float(np.median(valid)) if len(valid) else 1.
    d=np.maximum(nx[:,None]+ns[None,:]-2*x,0)
    return np.exp(-d/max(scale,1e-6))


def kernels(s,x):
    goal=rbf(gram(x["language"],s["language"]));out={"goal":goal}
    member={k:components(x[k],s[k])for k in ("exterior","wrist","fingers")}
    for name,sensors in VIEWS.items():
        pack=tuple(np.mean([member[k][j]for k in sensors],0)for j in range(4))
        for method,v in (("linear",pack[0]),("gaussian",rbf(pack))):
            out[method+"/"+name]=.1*goal+.45*v+.45*v*goal
    return out


def train(folder):
    s=load_npz(folder/"source.npz");y=s["y"].astype("d");assert len(y)==36
    kk=kernels(s,s)
    alpha={k:np.linalg.solve(v+3*np.eye(len(y)),y-y.mean()) for k,v in kk.items()}
    np.savez_compressed(folder/"dual.npz",**alpha)
    sensors,z,_=prep(s,s);lang=sensors["language"];target=torch.tensor(y,device="cuda",dtype=torch.float32)
    turn=signed_turn(z);_,u=torch.linalg.eigh((turn@turn.T).double());ref=F.normalize((turn.double().T@u[:,-1]).float(),dim=0)
    if (turn.mean(0)@ref)<0:ref=-ref
    cal=dict(angle=center_scale(turn@ref),direct=center_scale(z[:,-1]@ref))
    torch.save(dict(ref=ref.cpu(),cal=cal),folder/"reference.pt")
    log={}
    for seed in (11,22,33):
        draw=np.random.default_rng(9203+seed).integers(0,len(y),(300,24))
        for kind in ("angle_true","direct_true"):
            torch.manual_seed(seed);m=Surface().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.01)
            for i,b in enumerate(draw):
                idx=torch.as_tensor(b,device="cuda");pred=m(z[idx],lang[idx],ref,cal,kind);loss=(pred-target[idx]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                if i==5:grad=float(m.obs.weight.grad.norm())
            log[f"{kind}_{seed}"]=dict(source_training_mse=float((m(z,lang,ref,cal,kind)-target).square().mean().detach()),
                                      mixer_gradient=grad,trainable_parameters=sum(v.numel() for v in m.parameters()))
            torch.save(m.cpu().state_dict(),folder/f"{kind}_{seed}.pt")
    audit=dict(source=sha(folder/"source.npz"),protocol=sha(folder/"early_protocol.json"),code=sha(Path(__file__)),
               surface_code=sha(Path(__file__).with_name("third_model.py")),pairs=len(y),
               source_contrasts={str(i):int((y==i).sum())for i in (-1,0,1)},neural=log)
    (folder/"audit.json").write_text(json.dumps(audit,indent=2))


@torch.no_grad()
def predict(folder):
    s=load_npz(folder/"source.npz");x=load_npz(folder/"new.npz")
    assert len(x["ids"])==54
    k=kernels(s,x);coef=load_npz(folder/"dual.npz")
    results={name:[gram@coef[name]+s["y"].mean()]for name,gram in k.items()}
    sensors,z,_=prep(s,x);lang=sensors["language"]
    pack=torch.load(folder/"reference.pt",weights_only=True);ref=pack["ref"].cuda();cal=pack["cal"]
    for kind in ("angle_true","direct_true"):
        vals=[]
        for seed in (11,22,33):
            m=Surface().cuda().eval();m.load_state_dict(torch.load(folder/f"{kind}_{seed}.pt",weights_only=True))
            vals.append(m(z,lang,ref,cal,kind).cpu().numpy())
        results[kind]=vals
    rows=[]
    for i,key in enumerate(x["ids"]):
        individual={k:[float(a[i])for a in v]for k,v in results.items()}
        u={k:float(np.mean(v)) for k,v in individual.items()}
        rows.append(dict(id=str(key),utilities=u,choices={k:int(v>0)for k,v in u.items()},per_fit=individual))
    (folder/"decisions.json").write_text(json.dumps(dict(models=list(results),rows=rows,source=sha(folder/"source.npz"),
        packet=sha(folder/"new.npz"),primary=["linear/exterior_wrist","linear/fingers"]),indent=2,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.mha.set_fastpath_enabled(False)
    (train if sys.argv[1]=="fit" else predict)(Path(sys.argv[2]))
