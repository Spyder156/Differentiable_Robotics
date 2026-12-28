"""Measure three temporal visual paths on byte-checked, identically commanded native trajectories."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,os,sys
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from native import atomic_json,array_hash
from sensor import RegionalCamera
from register import sha
from compare import ALPHA,filtered


def register(root):
    study=root/"paired_camera";study.mkdir(exist_ok=True)
    cases=[dict(suite=s,task=k,init=12)for s in ("spatial","object","goal","10")for k in (0,4)]
    d=dict(cases=cases,source_arm="raw_11",selection="Predeclared 8 task/start cases, independent of their native outcome. Replay every actual stored command on a fresh native environment, verify every q/camera hash through each applied action and the native terminal flag. Report disagreement if the physics/render replay diverges.",
        measurements="Feed both complete frozen encoders the same live 256x256 exterior camera through the final action. Keep full original DINO CLS+4x4 raw cells (13056), full v1c (2304), causal EMA of DINO with current weight .25, and the separately whitened 544-D inputs actually supplied to the ACT. Same-image FP32/BF16 translation diagnostic shifts a single source photograph by negative one to positive one pixel in eighth pixel steps, bilinear resampling. Native physical motion and inverse image interpolation are distinct tests.",
        geometry="Compute adjacent velocity angle only when both speeds exceed 1e-6, path length, relative second differences, contact-vs-free statistics. The projections for the figure share an episode-specific DINO basis between raw and EMA; v1c uses its independently labelled basis. A sampled bend does not establish mathematical non-differentiability.",
        file=sha(Path(__file__)))
    out=study/"protocol.json"
    if out.exists():assert json.loads(out.read_text())==d
    else:atomic_json(out,d)
    return study,cases


class FullSensors:
    def __init__(self,root):
        self.raw=RegionalCamera(root,"raw");self.v1=RegionalCamera(root,"v1c")
    @torch.inference_mode()
    def tensors(self,x,prec):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=prec=="bf16"):
            normal=(x-self.raw.mean)/self.raw.dev
            original=self.raw.net(pixel_values=normal).last_hidden_state.float()
            grid=F.avg_pool2d(original[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,768)
            raw=torch.cat([original[:,0],grid.flatten(1)],1);v1=self.v1.net(normal).float()
        return raw,v1
    @torch.inference_mode()
    def encode(self,frames,prec="bf16"):
        array=[np.asarray(Image.fromarray(v).resize((224,224),Image.Resampling.BICUBIC))for v in frames];n=len(array)
        array+=[array[-1]]*(8-n);x=torch.from_numpy(np.stack(array)).permute(0,3,1,2).contiguous().cuda().float()/255
        raw,v1=self.tensors(x,prec);raw=raw[:n];v1=v1[:n]
        return raw.half().cpu().numpy(),v1.half().cpu().numpy()
    @torch.inference_mode()
    def shifts(self,rgb,prec):
        # No uint8 re-quantization after the continuous camera shift.
        x=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.BICUBIC));x=torch.as_tensor(x.copy(),device="cuda").permute(2,0,1)[None].float()/255
        outs=[[],[]];offset=np.linspace(-1,1,17)
        for i in range(0,len(offset),8):
            piece=offset[i:i+8];n=len(piece);piece=np.pad(piece,(0,8-n),mode="edge")
            transform=torch.eye(2,3,device="cuda").repeat(8,1,1);transform[:,0,2]=torch.from_numpy(piece).to(transform)*2/224
            grid=F.affine_grid(transform,(8,3,224,224),align_corners=False)
            image=F.grid_sample(x.expand(8,-1,-1,-1),grid,mode="bilinear",padding_mode="border",align_corners=False)
            for j,feat in enumerate(self.tensors(image,prec)):outs[j].append(feat[:n].cpu().numpy().astype("f"))
        return [np.concatenate(arr)for arr in outs]


def profile(x):
    d=np.diff(x.astype("f"),axis=0);speed=np.linalg.norm(d,axis=1);den=speed[1:]*speed[:-1];valid=den>1e-6
    turn=np.full(len(den),np.nan,dtype="f");turn[valid]=np.rad2deg(np.arccos(np.clip((d[1:]*d[:-1]).sum(-1)[valid]/den[valid],-1,1)))
    acc=np.linalg.norm(np.diff(d,axis=0),axis=1)
    return dict(median_turn=float(np.nanmedian(turn))if valid.any()else None,speed_median=float(np.median(speed)),path_length=float(speed.sum()),valid_turns=int(valid.sum()),n=len(x),
                acceleration_to_speed=float(np.median(acc)/(np.median(speed)+1e-8)),turn=turn,speed=speed)


def save_profile(study):
    summary={}
    for f in sorted(study.glob("*.npz")):
        if f.name=="subpixel.npz":continue
        with np.load(f)as v:
            fields=("full_raw","full_ema","full_v1c","compact_raw","compact_ema","compact_v1c")
            result={k:{n:val for n,val in profile(v[k]).items()if n not in("turn","speed")}for k in fields}
            summary[f.stem]=dict(fields=result,replay_front_exact=int(v["front_exact"].sum()),replay_q_exact=int(v["q_exact"].sum()),replay_frames=len(v["front_exact"]),raw_policy_input_max_abs=float(v["raw_max_abs"]),native_success=bool(v["success"]),start_exact=bool(v["exact_start"]),end_exact=bool(v["exact_end"]))
    atomic_json(study/"summary.json",summary)


@torch.inference_mode()
def capture(root):
    study,cases=register(root);torch.set_float32_matmul_precision("highest");cam=FullSensors(root)
    with np.load(root/"inputs/sensor_pairs.npz")as f:base=f["rgb"].copy()
    shifts={}
    for prec in ("bf16","fp32"):
        for i in (0,4,8,12):
            raw,v1=cam.shifts(base[i],prec)
            for k,x in (("raw",raw),("v1c",v1)):
                val=profile(x);shifts[f"{prec}_{k}_{i}"]=dict(median_turn=val["median_turn"],nonzero=val["valid_turns"],relative_acc=val["acceleration_to_speed"],speed=val["speed"].tolist())
    atomic_json(study/"subpixel.json",shifts)
    sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    env=Sim(port=22700,server=str(root/"inputs/server.py"),log=str(root/"logs/paired_camera_server.log"))
    try:
        for c in cases:
            name=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}";out=study/(name+".npz")
            if out.exists():continue
            with np.load(root/"native"/(name+"_raw_11.npz"))as orig:
                action=orig["a"];start=orig["start"];q=orig["q"];front=orig["img"];expected_z=orig["z"];ref_success=bool(orig["success"]);end_sha=str(orig["end"]);goal_subject=orig["terminals"];contact=orig["finger"][:,goal_subject].any((1,2));grasp=orig["grasp"][:,goal_subject].any(1);lift=(orig["grasp"][:,goal_subject]&(orig["rise"][:,goal_subject]>=.025)).any(1)
            obs=env.fresh_reset(c["suite"],c["task"],c["init"]);initial=np.array([env.fingerprint(),array_hash(obs["img"]),array_hash(obs["wrist"]),array_hash(obs["state"])])
            frames=[];allfront=[];allq=[];raw=[];v1=[];batch=[];qs=[]
            for j,cmd in enumerate(action):
                allfront.append(array_hash(obs["img"])==front[j]);allq.append(np.array_equal(obs["state"],q[j]));qs.append(obs["state"].copy());batch.append(obs["img"].copy())
                if j%2==0:frames.append(obs["img"][::2,::2].copy())
                if len(batch)==8 or j==len(action)-1:
                    a,b=cam.encode(batch);raw.extend(a);v1.extend(b);batch=[]
                obs.update(env.step(cmd))
            frames.append(obs["img"][::2,::2].copy());raw=np.stack(raw);v1=np.stack(v1)
            def condensed(x,reader,scene,cell):
                m,b,mp,bp=reader.p;x=torch.tensor(x,device="cuda").float()
                return torch.cat([((x[:,:scene]-m)@b)[:,None],(x[:,scene:].reshape(-1,16,cell)-mp)@bp],1).flatten(1).half().cpu().numpy()
            r=condensed(raw,cam.raw,768,768);v=condensed(v1,cam.v1,256,128);err=float(abs(r.astype("f")-expected_z.astype("f")).max())
            d=dict(**c,full_raw=raw,full_ema=filtered(raw),full_v1c=v1,compact_raw=r,compact_ema=filtered(r),compact_v1c=v,rgb=np.stack(frames),ticks=np.r_[np.arange(0,len(action),2),len(action)],
                   front_exact=np.array(allfront),q_exact=np.array(allq),exact_start=np.array_equal(initial,start),exact_end=env.fingerprint()==end_sha,raw_max_abs=err,
                   success=bool(obs["success"]),reference_success=ref_success,a=action,q=np.stack(qs),contact=contact,grasp=grasp,lift=lift)
            tmp=out.with_suffix(".part")
            with tmp.open("wb")as f:np.savez_compressed(f,**d)
            tmp.replace(out);print(name,len(action),int(np.sum(allfront)),err,flush=True)
    finally:env.close()
    save_profile(study);(study/"complete").write_text("complete\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","capture"));p.add_argument("root",type=Path);a=p.parse_args();register(a.root)
    if a.command=="capture":capture(a.root)
