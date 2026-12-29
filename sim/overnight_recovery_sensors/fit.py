"""Source-trained direct sensor returns. This process receives no evaluation outcomes."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch
from torch import nn


VIEWS = {
    "exterior": ("exterior",), "fingers": ("fingers",), "exterior_fingers": ("exterior","fingers"),
    "wrist": ("wrist",), "exterior_wrist": ("exterior","wrist"),
    "exterior_wrist_fingers": ("exterior","wrist","fingers"),
}


def load_stream():
    chunks={};data={};rows=None
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
        for member in archive:
            if not member.isfile():continue
            raw=archive.extractfile(member).read()
            if member.name.endswith(".npy"):
                chunks[Path(member.name).name]=np.load(io.BytesIO(raw))
            elif member.name=="inputs.npz":
                with np.load(io.BytesIO(raw))as f:data=dict(f)
            elif member.name=="rows.json":rows=json.loads(raw)
            elif member.name=="protocol.json":protocol=hashlib.sha256(raw).hexdigest()
    features=np.concatenate([chunks[k]for k in sorted(chunks)])
    assert len(features)==data["lookup"].max()+1
    assert data["cal_y"].shape==(60,) and len(rows)==330
    return data,rows,protocol,features


def gram(x):
    flat=np.ascontiguousarray(x.reshape(len(x),-1),dtype="f")
    flat-=flat[:60].mean(0)
    norms=np.einsum("ij,ij->i",flat,flat)
    scale=max(float(norms[:60].mean()),1e-10)
    return (flat@flat[:60].T).astype("d")/scale,norms.astype("d")/scale


def sensor_kernel(x):
    parts=(x[...,:256],x[...,256:]) if x.shape[-1]==2304 else (x,)
    grams=[];norms=[]
    for part in parts:
        for signal in (part,part-part[:,:1],np.diff(part,axis=1)):
            k,diag=gram(signal.copy())
            grams.append(k);norms.append(diag)
    return np.mean(grams,0),np.mean(norms,0)


def radial(k,diag):
    d=np.maximum(diag[:,None]+diag[None,:60]-2*k,0)
    off=d[:60][np.triu_indices(60,1)]
    scale=np.median(off[off>1e-8])
    return np.exp(-d/max(float(scale),1e-6))


def solve(k,y):
    alpha=np.linalg.solve(k[:60]+3*np.eye(60),y-y.mean())
    return k@alpha+y.mean(),alpha


class SensorMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.language=nn.Linear(512,24)
        self.cls=nn.Linear(256,24)
        self.patch=nn.Linear(128,24)
        self.positions=nn.Parameter(torch.randn(16,24)*.04)
        self.fingers=nn.Linear(2,24)
        self.time_code=nn.Parameter(torch.randn(20,24)*.04)
        self.motion=nn.Linear(48,24)
        self.head=nn.Sequential(nn.Linear(72,32),nn.GELU(),nn.Linear(32,1))

    def image(self,z,goal):
        cls=self.cls(z[...,:256])
        patches=self.patch(z[...,256:].reshape(*z.shape[:2],16,128))+self.positions
        weights=((goal[:,None,None,:]+cls[:,:,None,:])*torch.tanh(patches)).sum(-1)/24**.5
        return cls+(patches*weights.softmax(-1)[...,None]).sum(2)

    def forward(self,data,ids,view):
        goal=torch.tanh(self.language(data["language"][ids]))
        histories=[]
        for sensor in VIEWS[view]:
            if sensor=="fingers":histories.append(self.fingers(data[sensor][ids]))
            else:histories.append(self.image(data[sensor][ids],goal))
        z=torch.stack(histories).mean(0)
        seq=torch.tanh(self.motion(torch.cat([z,z-z[:,:1]],dim=-1))+self.time_code)
        weights=(seq*goal[:,None]).sum(-1).softmax(-1)
        pooled=(seq*weights[...,None]).sum(1)
        return self.head(torch.cat([pooled,seq[:,-1],goal],dim=-1)).squeeze(-1)


def normalized(x):
    axes=tuple(range(x.ndim-1))
    center=x[:60].mean(axes);scale=x[:60].std(axes).clip(1e-6)
    return (x-center)/scale


def run():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    d,rows,protocol,unique=load_stream()
    source=dict(exterior=unique[d["lookup"][:,0]].astype("f"), wrist=unique[d["lookup"][:,1]].astype("f"),
                fingers=d["jaw"].astype("f"),language=d["language"].copy())
    y=d["cal_y"].astype("d")
    assert all(r["id"].startswith("cal/")for r in rows[:60])
    out=Path("readouts");out.mkdir(exist_ok=True)
    scores={};coefficients={}
    kg,ng=gram(source["language"].copy()); goal=radial(kg,ng)
    sensors={s:sensor_kernel(source[s])for s in ("exterior","wrist","fingers")}
    scores["goal"],coefficients["goal"]=solve(goal,y)
    for view,pieces in VIEWS.items():
        k,n=(np.mean([sensors[s][i]for s in pieces],0) for i in (0,1))
        for name,sk in (("linear",k),("gaussian",radial(k,n))):
            conditioned=.1*goal+.45*sk+.45*goal*sk
            scores[name+"/"+view],coefficients[name+"_"+view]=solve(conditioned,y)
    np.savez_compressed(out/"dual.npz",**coefficients)
    tensors={k:torch.as_tensor(normalized(v),device="cuda") for k,v in source.items()}
    truth=torch.as_tensor(y.astype("f"),device="cuda")
    for seed in (11,22,33):
        draw=np.random.default_rng(3539+seed).integers(0,60,(300,24))
        for view in VIEWS:
            torch.manual_seed(seed)
            model=SensorMixer().cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            for idx in draw:
                ids=torch.as_tensor(idx,device="cuda")
                pred=model(tensors,ids,view)
                loss=(pred-truth[ids]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            with torch.no_grad():
                raw=np.concatenate([model(tensors,torch.arange(i,min(i+24,len(rows)),device="cuda"),view).cpu().numpy()
                                    for i in range(0,len(rows),24)])
            scores[f"mixer{seed}/"+view]=raw
            torch.save(model.state_dict(),out/f"{view}_{seed}.pt")
    for view in VIEWS:scores["mixer/"+view]=np.mean([scores[f"mixer{x}/"+view]for x in (11,22,33)],0)
    lock={"protocol":protocol,"fit_code":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "rows":[r["id"]for r in rows],"calibration_ids":[r["id"]for r in rows[:60]],
          "scores":{k:v.tolist() for k,v in scores.items()},
          "gpu_peak_bytes":torch.cuda.max_memory_reserved(),"heldout_labels_received":False}
    (out/"predictions.json").write_text(json.dumps(lock,separators=(",",":"),allow_nan=False))
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as archive:
        for p in sorted(out.iterdir()):archive.add(p,arcname="fits/"+p.name)


if __name__=="__main__":run()
