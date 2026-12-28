"""Augment the same full camera/ACT with either original or learned regional evidence."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import torch
from torch import nn
from actor import AttentionActor,Config
from data import Bank
from fit import objectives,evaluate
from native import Controller,atomic_json,read_actor
from register import sha


def settings(root):
    p=root/"camera_study/protocol.json";p.parent.mkdir(exist_ok=True)
    d=dict(seeds=[11,22,33],actors=["frozen_full","original_cells","learned_cells"],updates=4800,batch=80,validate=[1600,3200,4800],
           cases=[dict(suite=s,task=k,init=i,exposure="unseen"if s=="10"else"familiar")for s in ("spatial","object","goal","10")for k in (0,4,8)for i in (4,39)],
           main="Original regional cells versus the source-calibrated, physics-trained cells beside an unchanged 2304-dimensional measurement of the same RGB. The pre-trained ACT weights are identical at initialization; all parameters and a matched zero-initialized residual adapter are updated with expert action targets. Identical samples, optimizer, closed-loop cadence, and validation-only checkpoint selection. Compare both to untouched parent ACT. Each fit and each new start crosses all methods.",
           encoder_selection="Upstream chooses displacement vs observer by 6 nontarget source instructions with the preregistered combined forecast/inverse score. New camera training uses only 24 source instructions. Legacy v1c and PCA inherited.",
           independent_inputs="Camera network can observe the last five exterior frames, their monotone timestamps and actually applied intervening actions. No task labels or privileged geometry in the camera. The ACT also receives known text and robot state.",
           endpoints="Native LIBERO task completion, goal-associated bilateral held rise >=25mm, task-cluster matched rate differences, actual planner calls. All three methods use whole unchanged ordered plans of ten applied controls. Non-uniform-lag robustness is a separate upstream experiment.",
           code=sha(Path(__file__)),original_protocol=sha(root/"protocol.json"))
    if p.exists():assert json.loads(p.read_text())==d
    else:atomic_json(p,d)
    return d


class Projection:
    def __init__(self,path):
        with np.load(path)as f:self.p={k:torch.as_tensor(f[k],dtype=torch.float32,device="cuda")for k in ("mu2","basis2","mu3","basis3")}
    def __call__(self,z):
        p=self.p;scene=(z[...,:256]-p["mu2"])@p["basis2"]
        cells=(z[...,256:].reshape(*z.shape[:-1],16,128)-p["mu3"])@p["basis3"]
        return torch.cat([scene.unsqueeze(-2),cells],-2)


class FullMotor(AttentionActor):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.global_residual=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,96),nn.GELU(),nn.Linear(96,256))
        self.cell_residual=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,128))
        for m in (self.global_residual,self.cell_residual):nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    def mix(self,z,q,prev,tick,language):
        assert z.shape[-1]==2304+544
        full=z[...,:2304];side=z[...,2304:].reshape(*z.shape[:-1],17,32)
        residual=torch.cat([self.global_residual(side[...,0,:]),self.cell_residual(side[...,1:,:]).flatten(-2)],-1)
        return super().mix(full+self.vs*residual,q,prev,tick,language)


class RegionalBank(Bank):
    def batch(self,t,hist,horizon):
        (z,q,p,tick,lang),a,qt,ok,zf,eligible=super().batch(t,hist,horizon)
        ix=(t[:,None]+self.steps[65-hist:65]).maximum(self.fields["begin"][t,None])
        return (torch.cat([z,self.side[ix].float()],-1),q,p,tick,lang),a,qt,ok,zf,eligible


def load_stream(root):
    sys.path.insert(0,str(root/"camera_study/assets"));from motion import Stream
    return Stream.load(root/"camera_study/assets/selected.pt")


@torch.inference_mode()
def prepare(root,bank,kind):
    torch.set_float32_matmul_precision("highest")
    path=root/"camera_study"/(kind+".pt")
    if path.exists():
        bank.side=torch.load(path,map_location="cuda",weights_only=True);return
    proj=Projection(root/"camera_study/assets/projections.npz");d=bank.fields
    base=torch.cat([proj(x.float())for x in d["visual"].split(1024)]);T=len(base)
    source=base
    if kind=="learned_cells":
        stream=load_stream(root);net=stream.model
        source=torch.empty_like(base);limits=(torch.arange(T,device="cuda")-d["begin"]+1).clamp_max(5)
        for length in range(1,6):
            for indices in torch.where(limits==length)[0].split(192):
                ix=indices[:,None]+torch.arange(-length+1,1,device="cuda");local=ix-d["begin"][indices,None]
                u=torch.zeros(len(ix),length,8,7,device="cuda")
                m=torch.zeros(len(ix),length,8,dtype=torch.bool,device="cuda")
                u[:,:,0]=d["action"][(ix-1).clamp_min(0)];m[:,1:,0]=True
                source[indices]=net(base[ix],u,m,local.float()/20)[:,-1]
        err=0.
        for _,_,first,n in bank.episodes["validation"][:8]:
            stream.reset()
            for t in range(min(n,12)):
                live=stream.update(base[first+t],t/20,None if not t else d["action"][first+t-1:first+t])
                err=max(err,float((live-source[first+t]).abs().max()))
        assert err<.0001,err
        atomic_json(root/"camera_study/stream_parity.json",dict(max_abs=err,source_inputs="96 actual held-source observations in eight disjoint action histories; deployment stream vs batched training path",weights=sha(root/"camera_study/assets/selected.pt")))
    bank.side=source.flatten(1).half().contiguous()
    tmp=path.with_suffix(".part");torch.save(bank.side.cpu(),tmp);tmp.replace(path)


def fit(root,bank,kind,seed):
    spec=settings(root);out=root/"camera_study/models"/f"{kind}_{seed}.pt";receipt=out.with_suffix(".json")
    if receipt.exists():return
    base=root/"models"/f"causal_{seed}.pt";ck=torch.load(base,weights_only=True,map_location="cpu")
    torch.manual_seed(seed+151);model=FullMotor(Config(**ck["config"])).cuda()
    incompat=model.load_state_dict(ck["state"],strict=False);assert not incompat.unexpected_keys and all("residual" in k for k in incompat.missing_keys)
    g=torch.Generator(device="cuda").manual_seed(seed+713);torch.cuda.manual_seed(seed+811)
    side=[p for k,p in model.named_parameters()if "residual" in k];other=[p for k,p in model.named_parameters()if "residual"not in k]
    opt=torch.optim.AdamW([dict(params=other,lr=.00008),dict(params=side,lr=.00025)],weight_decay=.0003)
    first,last=bank.ranges["train"];best=float("inf");scores={};digest=hashlib.sha256();start=time.monotonic()
    torch.set_float32_matmul_precision("high")
    for j in range(1,spec["updates"]+1):
        t=torch.randint(first,last,(spec["batch"],),device="cuda",generator=g)
        if j%100==0:digest.update(t.cpu().numpy().tobytes())
        model.train();loss,_,_,_=objectives(model,bank.batch(t,12,20),True)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
        if j in spec["validate"]:
            scores[j]=evaluate(model,bank,"validation");v=scores[j]["action_l1"]
            if v<best:
                best=v;chosen=j;tmp=out.with_suffix(".part");torch.save(dict(config=vars(model.cfg),state=model.state_dict()),tmp);tmp.replace(out)
    atomic_json(receipt,dict(weights=sha(out),parent=sha(base),representation=kind,seed=seed,validation=scores,chosen=chosen,source_schedule=digest.hexdigest(),
         updates=spec["updates"],seconds=time.monotonic()-start,protocol=sha(root/"camera_study/protocol.json"),
         projection=sha(root/"camera_study/assets/projections.npz"),camera=sha(root/"camera_study/assets/selected.pt")if kind=="learned_cells"else"original"))
    print(kind,seed,chosen,best,flush=True)


class RegionalController(Controller):
    def __init__(self,actor,lang,proj,stream):
        super().__init__(actor,lang);self.project=proj;self.stream=stream;self.side_values=[]
    @torch.inference_mode()
    def step(self,z,q,t):
        with torch.autocast("cuda",enabled=False):
            cells=self.project(torch.as_tensor(z,device="cuda").float())
            if self.stream is not None:cells=self.stream.update(cells,t/20,self.previous[None]if t else None)
        side=cells.half().cpu().numpy().reshape(-1);self.side_values.append(side)
        return super().step(np.concatenate([z,side]),q,t)
    def measurements(self):return dict(regional_observed=np.stack(self.side_values))


def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","fit","prepare"));p.add_argument("root",type=Path);p.add_argument("--kind",choices=("original_cells","learned_cells"));p.add_argument("--seed",type=int);a=p.parse_args()
    settings(a.root)
    if a.command=="register":return
    bank=RegionalBank(a.root,("train","validation"));prepare(a.root,bank,a.kind)
    if a.command=="fit":fit(a.root,bank,a.kind,a.seed)
if __name__=="__main__":main()
