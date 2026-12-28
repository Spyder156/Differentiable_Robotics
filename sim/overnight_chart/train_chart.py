"""Fit a camera chart from within-episode motion and genuine measured pose changes."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from chart import Chart
from design import ARMS,atomic,register,sha


def draw(episodes,lookup,count,rng):
    ep=rng.integers(len(episodes),size=count)
    strides=rng.choice((1,2,4),size=count)
    starts=np.array([lookup[e["id"]]["start"] for e in episodes])
    sizes=np.array([lookup[e["id"]]["T"] for e in episodes])
    t=starts[ep]+(rng.random(count)*(sizes[ep]-2*strides)).astype(int)
    return np.stack((t,t+strides,t+2*strides),axis=1)


def relative(q,ro,i,j):
    step_rotation=(ro[j]*ro[i].inv()).as_rotvec()
    aperture=np.abs(q[:,6]-q[:,7])
    return np.column_stack((q[j,:3]-q[i,:3],step_rotation,aperture[j]-aperture[i])).astype("f")


def examples(root):
    source=root/"source";q=np.load(source/"all_state.npy");ro=Rotation.from_rotvec(q[:,3:6])
    episodes=json.loads((source/"static/data/design.json").read_text())["splits"]
    index={e["ep"]:e for e in json.loads((source/"index.json").read_text())}
    rng=np.random.default_rng(8031);rows={}
    for part,count in (("train",4096*48),("validation",3072),("unseen",4096)):
        ids=draw(episodes[part],index,count,rng)
        phys=np.stack([relative(q,ro,ids[:,k],ids[:,k+1]) for k in (0,1)],axis=1)
        rows[part]=(torch.tensor(ids,device="cuda"),torch.tensor(phys,device="cuda"))
    return rows


def losses(model,head,z,ids,target,div):
    a,b,c=model(z[ids.reshape(-1)].float()).view(len(ids),3,-1).unbind(1)
    first,last=(b-a)/model.scale,(c-b)/model.scale
    target=target/div
    read=F.smooth_l1_loss(head(torch.stack((first,last),1)),target)
    t0,t1=target.unbind(1);n0,n1=t0.norm(dim=1),t1.norm(dim=1);w=(n0*n1)/(1.+n0*n1)
    v0,v1=first.norm(dim=1),last.norm(dim=1)
    geom=(w*(F.cosine_similarity(first,last)-F.cosine_similarity(t0,t1)).square()).mean()
    pace=F.smooth_l1_loss((v1+.001).log()-(v0+.001).log(),(n1+.001).log()-(n0+.001).log(),reduction="none")
    return read+.5*geom+.1*(w*pace).mean(),torch.stack([read,geom,(w*pace).mean()])


def run(root):
    register(root)
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
    z=torch.tensor(np.load(root/"source/cache/static.npy",mmap_mode="r"),device="cuda")
    rows=examples(root);ids,y=rows["train"]
    div=y.square().mean((0,1)).sqrt().clamp_min(1e-5)
    sample=z[ids[::23,0]].float();center=sample.mean(0);scale=(sample-center).square().mean().sqrt()
    atomic(root/"design_source.json",dict(train=len(ids),validation=len(rows["validation"][0]),unseen=len(rows["unseen"][0]),
        center_rms=float(scale),physical_scale=div.tolist(),source_feature_file=sha(root/"source/cache/static.npy"),
        train_windows_sha=__import__("hashlib").sha256(ids.cpu().numpy().tobytes()).hexdigest()))
    for arm in ARMS:
        torch.manual_seed(991);torch.cuda.manual_seed(991)
        model=Chart(arm).cuda();model.center.copy_(center);model.scale.copy_(scale)
        head=torch.nn.Linear(2304,7,bias=False).cuda()
        assert torch.equal(model(sample[:16]),sample[:16])
        opt=torch.optim.AdamW([{"params":model.parameters(),"lr":.005},{"params":head.parameters(),"lr":.001}],weight_decay=.0001)
        evaluations={};best=float("inf");out=root/arm;out.mkdir(exist_ok=True)
        for step in range(1,4097):
            a=(step-1)*48;b=a+48
            val,_=losses(model,head,z,ids[a:b],y[a:b],div);opt.zero_grad(set_to_none=True);val.backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(),*head.parameters()],3.)
            opt.step()
            if step%1024==0:
                with torch.no_grad():
                    vi,vy=rows["validation"];values=[]
                    for k in range(0,len(vi),64):
                        v,m=losses(model,head,z,vi[k:k+64],vy[k:k+64],div);values.append(torch.cat((v[None],m)))
                    m=torch.stack(values).mean(0).tolist();evaluations[step]=m
                    if m[0]<best:
                        best=m[0];selected=step;tmp=out/"chart.part"
                        torch.save(dict(mode=arm,state=model.state_dict(),readout=head.state_dict(),physical_scale=div,checkpoint=step),tmp);tmp.replace(out/"chart.pt")
                    print(arm,step,m,flush=True)
        atomic(out/"chart.json",dict(arm=arm,selected=selected,scores=evaluations,weights=sha(out/"chart.pt"),source=sha(root/"design_source.json"),
            distance_factor=2 if arm=="bounded" else 64,all_dimensions=2304))
    (root/"chart_fit.complete").write_text("Two source-selected charts.\n")


if __name__=="__main__":run(Path(sys.argv[1]))
