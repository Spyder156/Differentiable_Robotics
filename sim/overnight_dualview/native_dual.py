"""Deploy one frozen stereo or repeated-camera ACT using causal native observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image
from motor_design import ARMS,SEEDS,VIEWS,protocol,sha,write
from native import Camera,Controller,array_hash,observe_trial,read_actor
from vector import store


class Sensor(Camera):
    batch=64

    def __init__(self,root,arm):
        self.base=root/"source"/arm
        super().__init__(root/"inputs",self.base/"weights.pt")
        self.projections={}
        for name in ("front","wrist"):
            with np.load(self.base/f"{name}_projection.npz") as p:
                self.projections[name]=[torch.as_tensor(p[f"{key}{i}"],device="cuda",dtype=torch.float32)
                                        for i in (2,3)for key in ("mu","basis")]

    @torch.inference_mode()
    def encode_pair(self,front,wrist):
        n=len(front);assert 0<n==len(wrist)<=self.batch//2
        images=[np.asarray(Image.fromarray(frame).resize((224,224),Image.Resampling.BICUBIC)) for frame in (*front,*wrist)]
        images.extend([images[-1]]*(self.batch-len(images)))
        raw=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda().float()/255
        with torch.autocast("cuda",dtype=torch.bfloat16):
            full=self.net((raw-self.mean)/self.dev).half().float()
        result=[]
        for i,name in enumerate(("front","wrist")):
            mean,basis,meanp,bp=self.projections[name]
            projected=torch.cat([((full[:,:256]-mean)@basis)[:,None],(full[:,256:].reshape(self.batch,16,128)-meanp)@bp],1)
            result.append(projected[i*n:(i+1)*n].half().cpu().numpy())
        return result


def stats(live,source):
    a,b=live.reshape(len(live),-1).astype("f"),source.reshape(len(source),-1).astype("f")
    cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    return dict(minimum_cos=float(cos.min()),mean_cos=float(cos.mean()),max_abs=float(abs(a-b).max()),
                centered_relative=float(np.linalg.norm(a-b)/np.linalg.norm(b-b.mean(0))))


def calibration(root,arm,camera):
    base=root/"source"/arm;out=root/"outputs"/arm/"sensor_parity.json"
    paths={p:sha(base/p)for p in ("weights.pt","front_projection.npz","wrist_projection.npz","sensor_pairs.npz")}
    if out.exists():
        old=json.loads(out.read_text());assert old["source"]==paths and old["code"]==sha(Path(__file__));return
    with np.load(base/"sensor_pairs.npz") as f:
        front,wrist=f["front_rgb"],f["wrist_rgb"];target=[f["front"],f["wrist"]];indices=f["episode_tick"]
    assert len(front)==len(wrist)==len(indices)>=8
    frames=[camera.encode_pair(front[j:j+8],wrist[j:j+8])for j in range(0,len(front),8)]
    singles=[camera.encode_pair([a],[b])for a,b in zip(front,wrist)]
    summary={}
    for i,view in enumerate(("front","wrist")):
        batched=np.concatenate([part[i]for part in frames]);one=np.concatenate([part[i]for part in singles])
        metrics=stats(batched,target[i]);metrics["peer_max_abs"]=float(abs(batched.astype("f")-one.astype("f")).max())
        assert metrics["minimum_cos"]>.994 and metrics["centered_relative"]<.13 and metrics["peer_max_abs"]<.0001,(view,metrics)
        summary[view]=metrics
    write(out,dict(code=sha(Path(__file__)),source=paths,summary=summary,source_indices=indices.tolist(),batch=64,
                   sensor="Same camera network and original source half rounding at both views. Both regional projection matrices see a fixed size-64 tensor. Read actual synchronized wrist even for the placebo, then replace its compact coefficients with the synchronized exterior ones."),True)


def deploy(root,arm,view,seed,width,port):
    torch.set_float32_matmul_precision("highest")
    spec=protocol(root);base=root/"outputs"/arm;tag=f"{view}_{seed}";inp=root/"inputs"
    for folder in ("native","locks","logs"):(base/folder).mkdir(parents=True,exist_ok=True)
    weight=base/"models"/(tag+".pt");wh=sha(weight);fit=json.loads(weight.with_suffix(".json").read_text())
    assert fit["weights"]==wh and fit["protocol"]==sha(root/"motor_protocol.json")
    sensor=Sensor(root,arm);calibration(root,arm,sensor)
    lock=base/"locks"/(tag+".json")
    if not lock.exists():assert not list((base/"native").glob("*_"+tag+".npz"))
    write(lock,dict(arm=arm,view=view,seed=seed,checkpoint=wh,fit=sha(weight.with_suffix(".json")),
                    source=sha(base/f"source_{view}.json"),protocol=sha(root/"motor_protocol.json"),sensor=sha(base/"sensor_parity.json"),
                    runtime={f:sha(inp/f) for f in ("sim_server.py","server.py","sim_client.py","grasp_state.py","native_probe.py","text_clip.npz","tasks.json")},
                    gpu=torch.cuda.get_device_name(),gpu_capability=list(torch.cuda.get_device_capability())),True)
    actor=read_actor(weight);lockhash=sha(lock);sys.path.insert(0,str(inp))
    from sim_client import Sim
    pool=ThreadPoolExecutor(width)
    envs=list(pool.map(lambda i:Sim(port=port+i,server=str(inp/"server.py"),log=str(base/"logs"/f"env_{i}.log")),range(width)))
    try:
        jobs=[]
        for c in spec["cases"]:
            dest=base/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
            if not dest.exists():jobs.append((c,dest))
        for start in range(0,len(jobs),width):
            pack=jobs[start:start+width]
            def reset(v):
                i,(case,_)=v;return envs[i].fresh_reset(case["suite"],case["task"],case["init"])
            observations=list(pool.map(reset,enumerate(pack)))
            sessions={i:observe_trial(envs[i],sensor,actor,base,tag,c,x,lockhash,Controller,wh)
                      for i,((c,_),x)in enumerate(zip(pack,observations))}
            front={i:next(g)for i,g in sessions.items()}
            kh={i:[] for i in sessions};films={i:[]for i in sessions}
            while front:
                ids=list(front);wrist=[observations[i]["wrist"]for i in ids]
                for i,img in zip(ids,wrist):
                    if len(kh[i])%8==0:films[i].append(img[::2,::2].copy())
                    kh[i].append(array_hash(img))
                a,b=sensor.encode_pair([front[i]for i in ids],wrist)
                z=np.concatenate((a,b if view=="dual" else a),axis=-1).reshape(len(ids),1088)
                acts=[sessions[i].send(row)for i,row in zip(ids,z)]
                changes=list(pool.map(lambda x:envs[x[0]].step(x[1]),zip(ids,acts)))
                for i,obs in zip(ids,changes):
                    try:front[i]=sessions[i].send(obs)
                    except StopIteration as finish:
                        rec=finish.value
                        assert len(kh[i])==int(rec["steps"])
                        films[i].append(obs["wrist"][::2,::2].copy())
                        assert len(films[i])==len(rec["rgb"])
                        rec.update(wrist_img=kh[i],wrist_rgb=films[i],end_wrist=array_hash(obs["wrist"]))
                        store(pack[i][1],rec)
                        print(arm,tag,pack[i][1].name,rec["steps"],int(rec["success"]),flush=True);del front[i]
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    assert len(list((base/"native").glob("*_"+tag+".npz")))==80
    (base/"locks"/(tag+".complete")).write_text("80\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("arm",choices=ARMS)
    p.add_argument("view",choices=VIEWS);p.add_argument("seed",type=int,choices=SEEDS);p.add_argument("--width",type=int,default=8);p.add_argument("--port",type=int,default=23320)
    a=p.parse_args();assert 1<=a.width<=8;deploy(a.root,a.arm,a.view,a.seed,a.width,a.port)
