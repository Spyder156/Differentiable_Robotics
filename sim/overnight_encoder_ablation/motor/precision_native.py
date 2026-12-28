"""Cross the arithmetic used to deploy each frozen camera with its original BF16-source motor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from design import ARMS,SEEDS,atomic,sealed,sha
from native import Controller,observe_trial,read_actor
from sensor import RegionalCamera
from vector import store


def register(root):
    parent=root/"motor_protocol.json";base=root/"camera_precision";base.mkdir(exist_ok=True)
    source=Path(__file__).parent
    plan=dict(parent=sha(parent),arms=list(ARMS),seeds=list(SEEDS),cases=json.loads(parent.read_text())["cases"],
        values=["FP32 all camera convolution/transformer/layernorm/global head/grid head, TF32 off","F16 round both original scene/cells and projected actor inputs exactly as canonical route","Projected with the identical arm-specific PCA and ACT source scalers","Identical FP16/BF16 motor pipeline, fitted weights, padded image batch, native observation, action count and proposal cadence"],
        question="Within each new camera's frozen motor, does the full native goal or named held-lift change when only live camera arithmetic switches from BF16 autocast to FP32? Training and source checkpoint selection stay fixed at the original BF16-source fit. This is a source-versus-deployment precision crossover; it does not estimate retraining consistently in FP32.",
        endpoint="Report both familiar task completion and long compositions. Frozen simple paired metric is FP32 minus canonical BF16 within each encoder arm; report difference of those two gains, conditional on the three observed fits. All starts and source-independent native outcomes retained.",
        audit="Compare all four pre-action start fingerprints, common applied action prefix, arriving q/exterior hashes, earliest differing applied arm or jaw command and full proposals inside the common physical prefix. Compare every source parity pair in both precisions. Unchanged trajectories stay in the denominator.",
        program={p:sha(source/p)for p in ("precision_native.py","precision_score.py")})
    out=base/"protocol.json"
    if not out.exists():
        assert not any((root/arm/"native").is_dir()and any((root/arm/"native").glob("*.npz"))for arm in ARMS)
    sealed(out,plan);return plan


class PrecisionCamera(RegionalCamera):
    @torch.inference_mode()
    def encode(self,frames):
        images=[np.asarray(Image.fromarray(frame).resize((224,224),Image.Resampling.BICUBIC))for frame in frames]
        n=len(images);images.extend([images[-1]]*(8-n))
        x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda().float()/255
        old_cudnn=torch.backends.cudnn.allow_tf32;old_matmul=torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
        try:
            with torch.autocast("cuda",enabled=False):
                norm=(x-self.mean)/self.dev
                z=self.net(norm).half().float()
                m,b,mp,bp=self.p
                result=torch.cat([((z[:,:256]-m)@b)[:,None],(z[:,256:].reshape(-1,16,128)-mp)@bp],1)
                return result[:n].flatten(1).half().cpu().numpy()
        finally:
            torch.backends.cudnn.allow_tf32=old_cudnn;torch.backends.cuda.matmul.allow_tf32=old_matmul


def difference(x,y):
    x=x.astype("f");y=y.astype("f")
    cos=(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    return dict(mean_cos=float(cos.mean()),minimum_cos=float(cos.min()),max_abs=float(np.abs(x-y).max()),
                centered_relative=float(np.linalg.norm(x-y)/np.linalg.norm(y-y.mean(0))))


@torch.inference_mode()
def source_check(root,arm):
    register(root);base=root/arm;study=root/"camera_precision"/arm;study.mkdir(parents=True,exist_ok=True)
    ref=base/"sensor_pairs.npz";path=study/"source.json"
    if path.exists():
        old=json.loads(path.read_text());assert old["reference"]==sha(ref) and old["camera"]==sha(root/"weights"/(arm+".pt"));return
    torch.set_float32_matmul_precision("highest");camera=PrecisionCamera(base,"v1c")
    with np.load(ref) as f:imgs=f["rgb"];expected=f["v1c"].reshape(len(imgs),544);ids=f["episode_tick"].tolist()
    encoders={"fp32":camera.encode,"bf16":lambda images:RegionalCamera.encode(camera,images)}
    values={};speed={}
    for key,encode in encoders.items():
        values[key]=np.concatenate([encode(imgs[k:k+8])for k in range(0,len(imgs),8)])
        singles=np.stack([encode([f])[0]for f in imgs]);assert np.array_equal(singles,values[key]),key
        encode(imgs[:8]);torch.cuda.synchronize();started=time.monotonic()
        for _ in range(12):encode(imgs[:8])
        torch.cuda.synchronize();speed[key]=(time.monotonic()-started)/12
    data=dict(camera=sha(root/"weights"/(arm+".pt")),projections=sha(base/"data/projections.npz"),reference=sha(ref),ids=ids,comparison={p:difference(v,expected)for p,v in values.items()},live_pair=difference(values["fp32"],values["bf16"]),
              seconds_per_padded_eight=speed,source_identical_batch_peers=True,protocol=sha(root/"camera_precision/protocol.json"))
    sealed(path,data);print(arm,json.dumps(data["comparison"]),speed,flush=True)


@torch.inference_mode()
def deploy(root,arm,seed,width=8,port=22740):
    plan=register(root);science=root/arm;study=root/"camera_precision"/arm
    for name in ("locks","native","logs"):(study/name).mkdir(parents=True,exist_ok=True)
    tag=f"{arm}_fp32_{seed}";canonical=f"{arm}_{seed}";src=science/"models"/(canonical+".pt")
    assert (science/"locks"/(canonical+".complete")).is_file()
    wh=sha(src);fit=json.loads(src.with_suffix(".json").read_text());assert fit["weights"]==wh
    source_check(root,arm);lock=study/"locks"/(tag+".json")
    if not lock.exists():assert not list((study/"native").glob("*_"+tag+".npz"))
    sealed(lock,dict(arm=arm,seed=seed,weights=wh,canonical=sha(science/"locks"/(canonical+".json")),protocol=sha(root/"camera_precision/protocol.json"),source=sha(study/"source.json"),baseline_dataset=sha(science/"motor_source.json"),device=torch.cuda.get_device_name()))
    lh=sha(lock);torch.set_float32_matmul_precision("highest");camera=PrecisionCamera(science,"v1c");actor=read_actor(src);inp=science/"inputs";sys.path.insert(0,str(inp))
    from sim_client import Sim
    pool=ThreadPoolExecutor(width)
    def start(i):return Sim(port=port+i,server=str(inp/"server.py"),log=str(study/"logs"/f"physics_{i}.log"))
    envs=list(pool.map(start,range(width)))
    try:
        cases=[]
        for c in plan["cases"]:
            path=study/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
            if not path.exists():cases.append((c,path))
        for j in range(0,len(cases),width):
            pack=cases[j:j+width]
            def reset(v):
                i,(c,_)=v;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
            obs=list(pool.map(reset,enumerate(pack)))
            trials={i:observe_trial(envs[i],camera,actor,study,tag,c,x,lh,Controller,wh)for i,((c,_),x)in enumerate(zip(pack,obs))}
            frames={i:next(g)for i,g in trials.items()}
            while frames:
                ids=list(frames);obs_z=camera.encode([frames[i]for i in ids]);cmd=[trials[i].send(v)for i,v in zip(ids,obs_z)]
                results=list(pool.map(lambda ic:envs[ic[0]].step(ic[1]),zip(ids,cmd)))
                for i,o in zip(ids,results):
                    try:frames[i]=trials[i].send(o)
                    except StopIteration as event:
                        value=event.value;store(pack[i][1],value);print(pack[i][1].stem,int(value["success"]),value["steps"],flush=True);del frames[i]
    finally:list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    assert len(list((study/"native").glob("*_"+tag+".npz")))==80
    (study/"locks"/(tag+".complete")).write_text("80\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("register","source","deploy"));p.add_argument("root",type=Path);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int,choices=SEEDS);p.add_argument("--width",type=int,default=8);a=p.parse_args()
    if a.action=="register":register(a.root)
    else:
        assert a.arm;os.environ["INERTIA_V1C"]=str(a.root/"weights"/(a.arm+".pt"))
        if a.action=="source":source_check(a.root,a.arm)
        else:assert a.seed is not None;deploy(a.root,a.arm,a.seed,a.width)
