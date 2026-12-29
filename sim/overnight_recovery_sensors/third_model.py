"""Full-space signed bend and parameter-matched direct native-return readouts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fit import SensorMixer


SEEDS=(11,22,33)
METHODS=("angle_true","angle_exchanged","direct_true","magnitude_true")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prep(source,input_data):
    normalized={}
    norms={}
    for key in ("exterior","wrist","fingers","language"):
        x=source[key].astype("f")
        axes=tuple(range(x.ndim-1))
        mean=x.mean(axes);std=x.std(axes).clip(1e-6)
        normalized[key]=torch.tensor((input_data[key].astype("f")-mean)/std,device="cuda")
        norms[key]=dict(mean=mean,std=std)
    z=torch.cat([normalized[k]/source[k].shape[-1]**.5 for k in ("exterior","wrist","fingers")],dim=-1)
    return normalized,z,norms


def signed_turn(z):
    return F.normalize(z[:,19]-z[:,15],dim=-1,eps=1e-8)-F.normalize(z[:,15]-z[:,11],dim=-1,eps=1e-8)


def center_scale(scores):
    return [float(torch.quantile(scores,.5)),max(float(scores.std(unbiased=False)),1e-5)]


class Surface(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.obs=nn.Linear(4610,width)
        self.goal=nn.Linear(512,width)
        self.position=nn.Parameter(.02*torch.randn(20,width))
        self.block=nn.TransformerEncoderLayer(width,4,128,dropout=0,batch_first=True,norm_first=True)
        self.up=nn.Linear(width,4610)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
        self.gain=nn.Parameter(torch.zeros(4610));self.offset=nn.Parameter(torch.zeros(1))
        self.register_buffer("mask",torch.triu(torch.ones(20,20,dtype=torch.bool),1))

    def path(self,z,lang):
        h=self.obs(z)*8+self.goal(lang)[:,None]+self.position
        return z+.035*self.up(self.block(h,src_mask=self.mask))

    def forward(self,z,lang,ref,cal,kind):
        s=self.path(z,lang)
        if kind=="direct_true":
            score=s[:,-1]@(ref+self.gain)+self.offset
            mean,sd=cal["direct"]
        else:
            elapsed=torch.linspace(0,1,20,device=z.device)
            s=s*(1+.5*torch.tanh(self.gain))+self.offset*elapsed[None,:,None]*ref[None,None,:]
            k=signed_turn(s)
            if kind=="magnitude_true":score=k.norm(dim=-1);mean,sd=cal["magnitude"]
            else:score=k@ref;mean,sd=cal["angle"]
        return torch.tanh((score-mean)/sd)


def load_npz(path):
    with np.load(path) as d:return dict(d)


def learn(folder):
    src=load_npz(folder/"source.npz");x,z,_=prep(src,src);lang=x["language"]
    y=torch.as_tensor(src["y"],device="cuda").float()
    shuffle=torch.as_tensor(src["exchange"],device="cuda")
    assert len(y)==60 and torch.equal(torch.sort(y).values,torch.sort(y[shuffle]).values)
    k=signed_turn(z)
    _,v=torch.linalg.eigh((k@k.T).double())
    ref=F.normalize((k.double().T@v[:,-1]).float(),dim=0)
    if float(k.mean(0)@ref)<0:ref=-ref
    cal={"angle":center_scale(k@ref),"magnitude":center_scale(k.norm(dim=-1)),"direct":center_scale(z[:,-1]@ref)}
    torch.save(dict(ref=ref.cpu(),cal=cal),folder/"reference.pt")
    trace={};count=None
    for seed in SEEDS:
        draw=np.random.default_rng(9203+seed).integers(0,60,(300,24))
        for name in METHODS:
            torch.manual_seed(seed);m=Surface().cuda().train()
            target=y[shuffle] if name=="angle_exchanged" else y
            opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.01)
            init=m(z,lang,ref,cal,name).detach()
            assert torch.equal(m.path(z,lang),z)
            for step,batch in enumerate(draw):
                i=torch.as_tensor(batch,device="cuda");p=m(z[i],lang[i],ref,cal,name)
                loss=F.mse_loss(p,target[i])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
                if step==5:grad=float(m.obs.weight.grad.norm())
            count=sum(v.numel() for v in m.parameters() if v.requires_grad)
            with torch.no_grad():
                pred=m(z,lang,ref,cal,name);before=m.path(z,lang)
                changed=z.clone();changed[:,13:]=torch.flip(changed[:,13:],[1])
                leak=float((before[:,:13]-m.path(changed,lang)[:,:13]).abs().max())
                assert leak<=1e-6 and grad>0 and torch.isfinite(pred).all()
                trace[name+str(seed)]=dict(initial_mse=float(F.mse_loss(init,target)),final_mse=float(F.mse_loss(pred,target)),
                     grad_in_visual_mixer=grad,maximum_future_to_prefix=leak,full_space=4610,trainable=count,
                     path_rms=float((before-z).square().mean().sqrt()),schedule=hashlib.sha256(draw.tobytes()).hexdigest())
            torch.save(m.cpu().state_dict(),folder/f"{name}_{seed}.pt")
            print(name,seed,flush=True)
    assert len(set(t["trainable"] for t in trace.values()))==1
    (folder/"audit.json").write_text(json.dumps(dict(fits=trace,calibration=cal,exchange_changed=int((y!=y[shuffle]).sum()),
                source=sha(folder/"source.npz"),code=sha(Path(__file__)),protocol=sha(folder/"third_protocol.json")),indent=2))


@torch.no_grad()
def predict(folder,packet,out):
    src=load_npz(folder/"source.npz")
    new=load_npz(packet)
    x,z,_=prep(src,new);refpack=torch.load(folder/"reference.pt",weights_only=True)
    ref=refpack["ref"].cuda();cal=refpack["cal"]
    limits=cal["angle"];intact=torch.tanh(((signed_turn(z)@ref)-limits[0])/limits[1]).cpu().tolist()
    estimates={"angle_intact":[intact]*3}
    ids=torch.arange(len(z),device="cuda")
    for seed in SEEDS:
        for name in METHODS:
            m=Surface().cuda().eval();m.load_state_dict(torch.load(folder/f"{name}_{seed}.pt",weights_only=True))
            score=m(z,x["language"],ref,cal,name).cpu().tolist();estimates.setdefault(name,[]).append(score)
        for name in ("fingers","wrist"):
            m=SensorMixer().cuda().eval();m.load_state_dict(torch.load(folder.parent/"readouts"/f"{name}_{seed}.pt",weights_only=True))
            score=m(x,ids,name).cpu().tolist();estimates.setdefault(name,[]).append(score)
    rows=[]
    for i,key in enumerate(new["ids"]):
        per={k:[float(v[j][i])for j in range(3)]for k,v in estimates.items()}
        util={k:float(np.mean(v))for k,v in per.items()}
        rows.append(dict(id=str(key),utilities=util,choices={k:int(v>0)for k,v in util.items()},per_seed=per))
    out.write_text(json.dumps(dict(seeds=SEEDS,models=list(estimates),rows=rows,packet=sha(packet)),indent=2,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.mha.set_fastpath_enabled(False)
    folder=Path(sys.argv[2])
    if sys.argv[1]=="fit":learn(folder)
    else:predict(folder,Path(sys.argv[3]),Path(sys.argv[4]))
