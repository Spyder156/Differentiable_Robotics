"""Frozen dual-camera DINO features, full-space turns and matched physical divergence by frame."""
import argparse,collections,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2Model
from turns import extract

R=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"))
def clean(s):return "".join(c for c in str(s).lower() if c.isalnum())
def norm_angle(a,b):
    z=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.rad2deg(np.arccos(np.clip((a*b).sum(-1)/np.maximum(z,1e-7),-1,1))).astype(np.float32)

class Camera:
    def __init__(self,device="cuda"):
        self.device=device;self.net=Dinov2Model.from_pretrained(str(R/"dino"),local_files_only=True).to(device).eval()
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None];self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        # A seeded semi-orthogonal map is used only to compress storage for supervised heads. Full 13,056-D turns and paired distances are measured separately.
        gen=np.random.default_rng(1931);p=np.linalg.qr(gen.normal(size=(768,96)))[0].astype(np.float32)
        self.P=torch.from_numpy(p).to(device)
    @torch.inference_mode()
    def encode(self,arr,full=False):
        x=torch.from_numpy(np.stack(arr)).to(self.device).permute(0,3,1,2).float()/255.
        x=F.interpolate(x,size=(224,224),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
        with torch.autocast(self.device,torch.bfloat16,enabled=self.device=="cuda"):
            h=self.net(pixel_values=(x-self.mean)/self.std).last_hidden_state.float()
        patches=F.adaptive_avg_pool2d(h[:,1:].reshape(len(h),16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(len(h),16,768)
        orig=torch.cat([h[:,:1],patches],1)
        z=(orig@self.P).half().cpu().numpy()
        return (z,orig.half().cpu().numpy()) if full else z

def safe_npz(p,**kw):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(".part")
    with tmp.open("wb") as out:np.savez_compressed(out,**kw)
    tmp.replace(p)

def root_targets():
    s=json.loads((R/"protocol.json").read_text())
    return {r["key"]:r for r in s["sources"]}

def feature_group(camera,rows,src,by_lang):
    keys={};images=[];records=[]
    for row in rows:
        with np.load(R/"data"/row["split"]/(row["id"]+".npz")) as f:
            d={k:f[k] for k in f.files if k not in ("rgb","wrist")}
            ticks=d["ticks"];i=np.flatnonzero(ticks%2==0)
            # All arms use identical tape-relative sample indices. A decision falling on an odd control uses the most recent available frame.
            bycam=[]
            for k in ("rgb","wrist"):
                color=f[k];indexes=[]
                for img in color[i]:
                    key=hashlib.blake2b(img.tobytes(),digest_size=16).digest()
                    if key not in keys:keys[key]=len(images);images.append(img)
                    indexes.append(keys[key])
                bycam.append(indexes)
            d["ix"]=i;d["maps"]=np.asarray(bycam).T;records.append((row,d))
    small=[];large=[]
    for i in range(0,len(images),48):
        a,b=camera.encode(images[i:i+48],True);small.append(a);large.append(b)
    small=np.concatenate(small);large=np.concatenate(large)
    nominal=next(d for r,d in records if r["mode"]=="nominal");nom_t=nominal['ticks'][nominal['ix']];nom_ids=nominal['maps']
    for row,d in records:
        sample=d["ix"];t=d["ticks"][sample];ix=d["maps"];z=small[ix];raw=large[ix].reshape(len(t),2,-1).astype(np.float32)
        diff=np.diff(raw,axis=0);mv=np.linalg.norm(diff,axis=-1)
        turn=norm_angle(diff[:-1],diff[1:]);turn[(mv[:-1]<1e-4)|(mv[1:]<1e-4)]=np.nan
        common,ii,jj=np.intersect1d(t,nom_t,assume_unique=True,return_indices=True)
        challenge=np.full((len(t),2),np.nan,np.float32);challenge[ii]=np.linalg.norm(raw[ii]-large[nom_ids[jj]].reshape(len(jj),2,-1).astype(np.float32),axis=-1)
        objects=d["truth_objects"].tolist();target=int(d["truth_target"]);g=d["truth_grasp"];height=d["truth_positions"][:,:,2]-d["truth_z0"]
        held=g&(height>=.025);dec=int(d["decision"]);valid=(d["ticks"]>=int(d["ref_grasp"])-20)&(d["ticks"]<=dec)
        stable=np.zeros_like(held)
        if len(g)>=3:stable[2:]=held[:-2]&held[1:-1]&held[2:]
        outcome=stable[valid].any(0);prev=np.concatenate([d["previous"][None],d["actions"]],axis=0)
        lang=by_lang.get(clean(d["language"]))
        if lang is None:raise KeyError(str(d["language"]))
        vf=R/"turns"/"raw"/row["split"]/(row["id"]+".npz")
        safe_npz(vf,**extract(raw,t,d))
        f=R/"features"/row["split"]/(row["id"]+".npz")
        safe_npz(f,z=z,q=d["q"][sample],prev=prev[sample],ticks=t,goal=lang.astype(np.float32),objects=objects,target=target,
                 outcome=outcome,grasp=g[sample],held=held[sample],stable=stable[sample],touch=d["truth_touch"][sample].any(-1),
                 height=height[sample],ref_grasp=d["ref_grasp"],ref_lift=d["ref_lift"],ref_close=d["ref_close"],decision=d["decision"],
                 full_dino_step=mv,full_dino_turn=turn,full_dino_nominal_distance=challenge,exact_pixels_vs_nominal=np.array([[(t[k] in nom_t) and ix[k,v]==nom_ids[np.searchsorted(nom_t,t[k]),v] for v in (0,1)] for k in range(len(t))]),
                 task_name=row["task_name"],group=row["group"],mode=row["mode"],source=row["case"],init=row["init"])

def main():
    a=argparse.ArgumentParser();a.add_argument("--once",action="store_true");x=a.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");net=Camera();src=root_targets()
    with np.load(R/"language/text_clip.npz") as f:by_lang={clean(n):t[m.astype(bool)].mean(0) for n,t,m in zip(f["sentences"],f["tokens"],f["mask"])}
    groups=collections.defaultdict(list)
    for line in (R/"manifest.jsonl").read_text().splitlines():
        q=json.loads(line);groups[q["group"]].append(q)
    done=set()
    while True:
        progress=False
        for key,rows in groups.items():
            if key in done:continue
            if all((R/"features"/r["split"]/(r["id"]+".npz")).exists() for r in rows):done.add(key);continue
            if not all((R/"data"/r["split"]/(r["id"]+".npz")).exists() for r in rows):continue
            t=time.time();feature_group(net,rows,src,by_lang);done.add(key);progress=True
            if len(done)%5==0:print("groups",len(done),len(groups),"last_sec",round(time.time()-t,2),flush=True)
        if len(done)==len(groups):(R/"features.complete").write_text(str(time.time()));break
        if x.once:break
        if not progress:time.sleep(10)
if __name__=="__main__":main()
