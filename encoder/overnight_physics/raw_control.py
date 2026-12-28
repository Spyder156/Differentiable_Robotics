"""Same original pixels, physical targets, 17x32 source bases and independent readout for raw DINO."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2Model
from streams import FrameReader,digest,write,wait,roster,shift
from servo_head import ridge,predict
from fork_audit import paired,scores,geometry,REGIONS
from data import robot

class Original(torch.nn.Module):
    def __init__(self,folder):
        super().__init__();self.base=Dinov2Model.from_pretrained(str(folder),local_files_only=True).eval()
    def forward(self,x):
        z=self.base(pixel_values=x).last_hidden_state;patch=z[:,1:].reshape(-1,16,16,768).permute(0,3,1,2)
        grid=F.avg_pool2d(patch,4).permute(0,2,3,1).flatten(1)
        return torch.cat([z[:,0],grid],1)


class RawReader(FrameReader):
    def __init__(self,root):
        self.net=Original(root/"core/dino").cuda().eval();self.precision="fp32"
        self.proj={k:torch.tensor(v,device="cuda") for k,v in np.load(root/"core/projections.npz").items()}
        self.mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];self.sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def cells(self,x):
        p=self.proj
        return torch.cat([((x[:,:768]-p["mu0"])@p["basis0"])[:,None],(x[:,768:].reshape(-1,16,768)-p["mu1"])@p["basis1"]],1)


def run(root):
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=root/"results/raw_control_aligned";out.mkdir(exist_ok=True)
    wait(root/"core/dino/SHA256SUMS");reader=RawReader(root);rows=roster(root)
    cells=root/"raw_forks_strict";cells.mkdir(exist_ok=True)
    dat=[]
    for r in rows:
        p=cells/(r["key"]+".npz");s=root/r["folder"]/"scenes"/(r["key"]+".npz")
        if not p.exists():
            with np.load(s) as f:
                rgb=f["rgb"];h=[4,8] if rgb.shape[1]==2 else list(range(1,9));ii=[h.index(4),h.index(8)]
                view=np.concatenate([f["history"][3:4],rgb[:,ii].reshape(-1,224,224,3)]);offsets=[3]+[h[j%2] for j in range(14)]
                optical=np.stack([shift(im,r["key"]+"/opt/"+str(3 if j==0 else 4+h.index(offsets[j]))) for j,im in enumerate(view)])
                z=reader(np.concatenate([view,optical])).reshape(2,15,17,32)
                np.savez_compressed(p,base=z[:,0],end=z[:,1:].reshape(2,7,2,17,32),q=f["q"][:,ii],initial=f["history_q"][-1])
        # q records all eight physical controls even when only two RGB endpoints were retained.
        # Read the common measured target directly from the original file at ticks four and eight.
        with np.load(p) as f, np.load(s) as raw:
            observed={k:torch.tensor(f[k],device="cuda").float() for k in ("base","end","initial")}
            assert raw["q"].shape[1]==8
            observed["q"]=torch.tensor(raw["q"][:,[3,7]],device="cuda").float()
            dat.append(observed)
    parts=np.array([r["part"] for r in rows]);R=torch.randn(544,192,device="cuda",generator=torch.Generator(device="cuda").manual_seed(2519))/544**.5
    d={k:torch.stack([v[k] for v in dat]) for k in dat[0]};q=(robot(d["q"])-robot(d["initial"])[:,None,None])*1000
    train=parts=="train";val=parts=="validation"
    fitted={};choice={}
    for h in range(2):
        for reg in REGIONS:
            k=f"{[4,8][h]}_{reg}";z=d["end"][:,0,:,h];base=d["base"][:,0,None].expand_as(z);x=paired(base,z,reg,R)
            y=torch.cat([torch.eye(7,device="cuda")[None].expand(len(z),-1,-1),q[:,:,h]],-1);fits=[]
            for l in (.003,.03,.3):
                par=ridge(x[train],y[train],l);pred=predict(x[val],par);v=scores(pred,q[val,:,h]).mean(0)
                fits.append((float(v[1]+.5*v[2]+10*(1-v[0])),l,par))
            w=min(range(len(fits)),key=lambda j:fits[j][0]);fitted[k]=fits[w][2];choice[k]=[v[:2] for v in fits]
    ck=out/"readout.pt";torch.save({k:{j:i.cpu() for j,i in v.items()} for k,v in fitted.items()},ck)
    write(out/"source_lock.json",dict(precision="FP32; cudnn and matmul TF32 both explicitly disabled; FP16 final coordinate storage",model=digest(root/"core/dino/model.safetensors"),bases=digest(root/"core/projections.npz"),readout=digest(ck),source_choices=choice,implementation=digest(Path(__file__))))
    record={}
    for h in range(2):
        for view in (0,1):
            z=d["end"][:,view,:,h];base=d["base"][:,view,None].expand_as(z)
            for reg in REGIONS:
                k=f"{[4,8][h]}_{reg}";pr=predict(paired(base,z,reg,R),fitted[k]);record[k+("_shifted" if view else "_clean")]=scores(pr,q[:,:,h]).cpu().numpy()
        for k,v in geometry(d["end"][:,0,:,h],d["end"][:,1,:,h]).items():record[f"{[4,8][h]}_{k}_geometry"]=v
    np.savez_compressed(out/"scores.npz",**record,groups=parts,task=np.array([r["group"] for r in rows]),key=np.array([r["key"] for r in rows]))
    write(out/"complete.json",dict(scores=digest(out/"scores.npz"),counts={str(k):int((parts==k).sum()) for k in set(parts)}))
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
