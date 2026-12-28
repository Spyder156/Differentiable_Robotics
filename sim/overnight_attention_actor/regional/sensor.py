"""Measure both actual frozen encoders on the same calibrated source RGB and spatial cells."""
from pathlib import Path
import argparse,os,time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from native import Camera,atomic_json
from register import sha
from compare import ALPHA


class RegionalCamera(Camera):
    def __init__(self,root,kind):
        super().__init__(root/"inputs",Path(os.environ["INERTIA_V1C"]));self.kind=kind
        if kind!="v1c":
            from transformers import Dinov2Model
            del self.net
            self.net=Dinov2Model.from_pretrained(str(root/"inputs/dino"),local_files_only=True).cuda().eval()
        with np.load(root/"data/projections.npz")as f:
            idx=2 if kind=="v1c"else 0;self.p=[torch.tensor(f[k+str(j)],device="cuda",dtype=torch.float32)for j in (idx,idx+1)for k in ("mu","basis")]
    @torch.inference_mode()
    def encode(self,frames,prec="bf16"):
        images=[np.asarray(Image.fromarray(f).resize((224,224),Image.Resampling.BICUBIC))for f in frames];n=len(images);images += [images[-1]]*(8-n)
        x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda().float()/255
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=prec=="bf16"):
            norm=(x-self.mean)/self.dev
            if self.kind=="v1c":
                z=self.net(norm)
                z=z.half().float()if prec=="bf16"else z.float()
                cls=z[:,:256];reg=z[:,256:].reshape(-1,16,128)
            else:
                h=self.net(pixel_values=norm).last_hidden_state.float()
                cls=h[:,0];reg=F.avg_pool2d(h[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,768)
                if prec=="bf16":cls=cls.half().float();reg=reg.half().float()
        m0,b0,m1,b1=self.p;out=torch.cat([((cls-m0)@b0)[:,None],(reg-m1)@b1],1)
        return out[:n].flatten(1).half().cpu().numpy()if prec=="bf16"else out[:n].flatten(1).float().cpu().numpy()


def parity(root):
    from compare import filtered
    torch.set_float32_matmul_precision("highest");res={}
    with np.load(root/"inputs/sensor_pairs.npz")as f:
        images=f["rgb"].copy();source={k:f[k].reshape(len(images),-1).astype("f")for k in ("raw","v1c")};ids=f["episode_tick"].tolist()
    for kind in ("raw","v1c"):
        cam=RegionalCamera(root,kind);expected=source[kind];stats={}
        for prec in ("bf16","fp32"):
            actual=np.concatenate([cam.encode(images[i:i+8],prec)for i in range(0,len(images),8)]).astype("f")
            single=np.stack([cam.encode([im],prec)[0]for im in images]).astype("f")
            cosine=(actual*expected).sum(1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(expected,axis=1))
            stats[prec]=dict(mean_cos=float(cosine.mean()),minimum_cos=float(cosine.min()),relative_centered=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected-expected.mean(0))),max_abs=float(abs(actual-expected).max()),peers_max_abs=float(abs(single-actual).max()))
        assert stats["bf16"]["minimum_cos"]>.994 and stats["bf16"]["relative_centered"]<.13 and stats["bf16"]["peers_max_abs"]<.0001,(kind,stats)
        res[kind]=stats
    a=source["raw"].astype("f2");ema=filtered(a);trial=a.copy();trial[9:]*=-1;assert np.array_equal(filtered(trial)[:9],ema[:9]) and np.array_equal(ema[0],a[0])
    atomic_json(root/"camera_parity.json",dict(precisions=res,samples=ids,source=sha(root/"inputs/sensor_pairs.npz"),raw=sha(root/"inputs/dino/model.safetensors"),v1c=sha(Path(os.environ["INERTIA_V1C"])),pca=sha(root/"data/projections.npz"),causal_ema_alpha=ALPHA,future_perturbation_prefix_equal=True,
           rationale="All live branches use eight-padded BF16 original encoders and float32 projection with FP16 source feature storage. Source calibration uses exactly the linked original episode/time. Camera coordinates are whitened independently in each original source PCA."))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);parity(p.parse_args().root)
