"""Fit and apply registered sequential-credit controls without writing bulky cloud scratch."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch
from torch.nn import functional as F

from third_model import Surface,center_scale,prep,signed_turn
from timing_model import flatten,objective


def unpack():
    items={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*")as stream:
        for blob in stream:
            if blob.isfile():items[Path(blob.name).name]=stream.extractfile(blob).read()
    return items


def arr(raw):
    with np.load(io.BytesIO(raw))as pack:return dict(pack)


def output_tar(files):
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|")as out:
        for key,value in files.items():
            if isinstance(value,dict):
                buf=io.BytesIO();torch.save(value,buf);value=buf.getvalue()
            info=tarfile.TarInfo(key);info.size=len(value);out.addfile(info,io.BytesIO(value))


def train(mode):
    d=unpack();raw=arr(d["source.npz"]);src=flatten(raw);inputs,z,_=prep(src,src);lang=inputs["language"]
    y=torch.tensor(raw["returns"],device="cuda");count=len(y)
    assert count==(36 if mode=="independent" else 60)
    turn=signed_turn(z);_,u=torch.linalg.eigh((turn@turn.T).double())
    ref=F.normalize((turn.double().T@u[:,-1]).float(),dim=0)
    if (turn.mean(0)@ref)<0:ref=-ref
    cal=dict(angle=center_scale(turn@ref),magnitude=center_scale(turn.norm(dim=-1)),direct=center_scale(z[:,-1]@ref))
    models=["angle_true","direct_true"] if mode=="independent" else ["angle_true","direct_true","magnitude_true"]
    out={"reference.pt":dict(ref=ref.cpu(),cal=cal)}
    audit={}
    for seed in (11,22,33):
        schedule=np.random.default_rng(9203+seed).integers(0,count,(300,24))
        for kind in models:
            torch.manual_seed(seed);m=Surface().cuda().train();opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.01)
            for step,batch in enumerate(schedule):
                idx=torch.as_tensor(batch,device="cuda");indices=torch.stack((2*idx,2*idx+1),1).flatten()
                v=m(z[indices],lang[indices],ref,cal,kind).reshape(-1,2);r=y[idx]
                pe,pl=(3*v).sigmoid().T
                if mode=="independent":
                    J=.5*(pe*r[:,0]+(1-pe)*r[:,2]+pl*r[:,1]+(1-pl)*r[:,2])
                else:J=objective(v[:,0],v[:,1],r)
                opt.zero_grad(set_to_none=True);(-J.mean()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                if step==5:grad=float(m.obs.weight.grad.norm())
            state=m.cpu().state_dict();key=f"{kind}_{seed}"
            out[key+".pt"]=state;audit[key]=dict(schedule=hashlib.sha256(schedule.tobytes()).hexdigest(),mixer_gradient=grad,
                              parameter_count=sum(x.numel()for x in m.parameters()))
    out["audit.json"]=json.dumps(dict(mode=mode,n_source=count,fits=audit,objective="independent local"if mode=="independent" else "exact sequential",
           source=hashlib.sha256(d["source.npz"]).hexdigest(),protocol=hashlib.sha256(d["extension_protocol.json"]).hexdigest(),
           model_code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),calibration=cal),indent=2).encode()
    output_tar(out)


@torch.no_grad()
def infer(mode):
    d=unpack();s=flatten(arr(d["source.npz"]));test=arr(d["new.npz"]);assert len(test["ids"])==(54 if mode=="independent"else 90)
    x,z,_=prep(s,flatten(test));lang=x["language"]
    def state(k):return torch.load(io.BytesIO(d[k+".pt"]),weights_only=True)
    r=state("reference");ref=r["ref"].cuda();cal=r["cal"]
    methods=["angle_true","direct_true"] if mode=="independent"else ["angle_true","direct_true","magnitude_true"]
    forecasts={}
    if mode=="union":
        mu,sd=cal["angle"];val=torch.tanh(((signed_turn(z)@ref)-mu)/sd).reshape(-1,2).cpu().numpy()
        forecasts["angle_intact"]=np.stack([val]*3)
    for k in methods:
        per=[]
        for seed in (11,22,33):
            m=Surface().cuda().eval();m.load_state_dict(state(f"{k}_{seed}"))
            per.append(np.stack([m(z[j::2],lang[j::2],ref,cal,k).cpu().numpy()for j in (0,1)],axis=1))
        forecasts[k]=np.stack(per)
    rows=[]
    for i,key in enumerate(test["ids"]):
        vals={k:dict(early=v[:,i,0].tolist(),late=v[:,i,1].tolist())for k,v in forecasts.items()}
        e={k:float(np.mean(v["early"]))for k,v in vals.items()};l={k:float(np.mean(v["late"]))for k,v in vals.items()}
        rows.append(dict(id=str(key),early_utilities=e,late_utilities=l,per_seed=vals,
                 choices={k:"early_retry"if e[k]>0 else "late_retry"if l[k]>0 else "carry"for k in vals}))
    print(json.dumps(dict(rows=rows,seeds=[11,22,33],models=list(forecasts),primary=["angle_true","direct_true"],
                packet=hashlib.sha256(d["new.npz"]).hexdigest(),mode=mode),indent=2,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    (train if sys.argv[1]=="fit" else infer)(sys.argv[2])
