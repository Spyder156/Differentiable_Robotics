"""A fixed full-space cutter and a parameter-matched pair of conditional readouts."""
import io
import json
import sys
import tarfile
import numpy as np
import torch
from torch import nn
from gate import Gate,calibration,inputs,expected,hard,turn

KINDS=("energy","context_turn","context_direct")
SEEDS=(11,22,33)

def calibrate(data):
    norm=calibration(data)
    observed=torch.from_numpy(data["emission"].reshape(-1,9,192)[data["available"].reshape(-1)]).float()
    h=(observed-norm["hm"])/norm["hs"]
    for kind in KINDS:
        x=h[:,-1] if kind=="context_direct" else turn(h)
        rms=x.square().mean().sqrt().clamp_min(.001)
        raw=x.norm(dim=-1) if kind=="energy" else (x/rms).square().mean(-1)
        norm[kind]=torch.stack([rms,raw.median(),raw.std(unbiased=False).clamp_min(.005)])
    return norm

class Curvature(Gate):
    def __init__(self,kind,norm):
        super().__init__("signed",norm)
        self.rule=kind
        del self.gain
        del self.bias
        if kind!="energy":
            self.query=nn.Sequential(nn.Linear(512+20*9,64),nn.GELU(),nn.Linear(64,2*192))
            nn.init.normal_(self.query[-1].weight,std=.002)
            nn.init.zeros_(self.query[-1].bias)

    def forward(self,emission,queue,age,language):
        h=self.surface(emission,queue,age,language)
        rms,center,scale=getattr(self,self.rule).unbind()
        if self.rule=="energy":
            raw=turn(h).norm(dim=-1)
        else:
            v=(h[:,-1] if self.rule=="context_direct" else turn(h))/rms
            condition=torch.cat(((language-self.gm)/self.gs,queue[:,-1].flatten(1)),dim=1)
            linear,weight=self.query(condition).tanh().chunk(2,1)
            raw=(linear*v).sum(-1)/(192**.5)+((1+.75*weight)*v.square()).mean(-1)
        return torch.tanh((raw-center)/scale)

def train(data,goals):
    norm=calibrate(data);xs,av=inputs(data,"cuda")
    rewards=torch.tensor([goals[i] for i in data["ids"].tolist()],device="cuda",dtype=torch.float32)
    weights={};details={}
    for kind in KINDS:
        weights[kind]=[];details[kind]=[]
        for seed in SEEDS:
            torch.manual_seed(seed);model=Curvature(kind,norm).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.01)
            batches=np.random.default_rng(seed+9203).integers(0,len(rewards),(300,24))
            for step,b in enumerate(batches):
                ix=torch.as_tensor(b,device="cuda");which=torch.stack([2*ix,2*ix+1],1).flatten()
                v=model(*(x[which] for x in xs)).reshape(-1,2)
                loss=-expected(v,rewards[ix],av[ix]).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                if step==9:gradient=float(model.write_back.weight.grad.norm())
                torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            with torch.inference_mode():
                s=model.eval()(*xs).reshape(-1,2);e,l=hard(s,av)
                count=int(torch.where(e,rewards[:,0],torch.where(l,rewards[:,1],rewards[:,2])).sum())
            weights[kind].append(model.cpu().state_dict())
            details[kind].append(dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),source_goals=count,mixer_gradient=gradient))
    assert details["context_turn"][0]["parameters"]==details["context_direct"][0]["parameters"]
    return dict(norm=norm,models=weights,details=details)

@torch.inference_mode()
def decide(pack,data):
    xs,av=inputs(data,"cpu");rows={k:{} for k in data["ids"].tolist()}
    for kind in KINDS:
        val=[]
        for state in pack["models"][kind]:
            model=Curvature(kind,pack["norm"]);model.load_state_dict(state)
            val.append(model.eval()(*xs).reshape(-1,2))
        s=torch.stack(val).mean(0);e,l=hard(s,av)
        for i,rid in enumerate(rows):
            rows[rid][kind]=dict(choice="early" if e[i] else "late" if l[i] else "carry",score=s[i].tolist())
    return rows

def packet():
    raw={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|") as tar:
        for item in tar:raw[item.name]=tar.extractfile(item).read()
    with np.load(io.BytesIO(raw["data.npz"])) as z:data=dict(z)
    data["queue"]*=data["queue"][...,8:9].copy()
    assert len(data["ids"]) in (60,90) and np.array_equal(data["queue"][...,7],data["queue"][...,8])
    return data,raw

if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    data,input_files=packet()
    if sys.argv[1]=="fit":
        torch.cuda.set_per_process_memory_fraction(.13)
        weights=train(data,json.loads(input_files["goals.json"]))
        buf=io.BytesIO();torch.save(weights,buf);sys.stdout.buffer.write(buf.getvalue())
    else:
        weights=torch.load(io.BytesIO(input_files["weights.pt"]),map_location="cpu",weights_only=True)
        sys.stdout.write(json.dumps(decide(weights,data),separators=(",",":")))
