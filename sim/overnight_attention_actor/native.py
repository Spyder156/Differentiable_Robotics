"""Native exterior-camera ACT deployment and post-episode named-object audit."""
from collections import deque
from pathlib import Path
import argparse,hashlib,json,os,re,sys
import numpy as np
from PIL import Image
import torch
from actor import AttentionActor,Config
from register import sha


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def atomic_json(path,x):
    tmp=path.with_suffix(".part");tmp.write_text(json.dumps(x,indent=2)+"\n");tmp.replace(path)


def read_actor(path):
    ck=torch.load(path,map_location="cuda",weights_only=True);cfg=Config(**ck["config"])
    model=AttentionActor(cfg).cuda().eval();model.load_state_dict(ck["state"]);return model


class Camera:
    def __init__(self,inputs,checkpoint):
        sys.path.insert(0,str(inputs))
        from grasp_state import Features
        self.net=Features(checkpoint,inputs/"dinov2_base_config.json").cuda().eval()
        self.mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
        self.dev=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
        with np.load(inputs/"text_clip.npz")as f:
            self.language=torch.as_tensor((f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
        self.ids={self.clean(v):int(k)for k,v in json.loads((inputs/"tasks.json").read_text()).items()}
    @staticmethod
    def clean(s):return re.sub("[^a-z0-9 ]","",s.lower()).strip()
    @torch.inference_mode()
    def encode(self,frames,precision="bf16"):
        images=[np.asarray(Image.fromarray(f).resize((224,224),Image.Resampling.BICUBIC))for f in frames]
        n=len(images);images+= [images[-1]]*(8-n)
        x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda().float()/255
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=precision=="bf16"):
            features=self.net((x-self.mean)/self.dev)
        return features[:n].half().cpu().numpy() if precision=="bf16"else features[:n].float().cpu().numpy()


class Controller:
    """Exposes exactly the observed frames to the mixer and executes its ordered native actions."""
    def __init__(self,actor,language):
        self.actor=actor;self.lang=language.reshape(1,-1);self.hist=deque(maxlen=actor.cfg.history)
        self.previous=np.zeros(7,"f");self.plan=None;self.steps=0;self.age=0
    def batch(self):
        seq=list(self.hist);seq=[seq[0]]*(self.actor.cfg.history-len(seq))+seq
        arr=[torch.as_tensor(np.stack(x),device="cuda")[None] for x in zip(*seq)]
        return arr[0].float(),arr[1].float(),arr[2].float(),arr[3],self.lang
    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t))
        start=(t%10==0);memory=None
        if start:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                memory=self.actor.mix(*self.batch());normalized=self.actor.plan(memory)[0].float()
            self.plan=self.actor.native(normalized)[0].cpu().numpy();self.age=0
        command=self.plan[self.age].copy();self.previous=command;self.age+=1;self.steps+=1
        return command,memory


def lock(root,phase,variants,seeds=None):
    spec=json.loads((root/"protocol.json").read_text());p=root/"locks"/(phase+".json")
    state={};batches={};inputref=root/"inputs"
    for s in (seeds or spec["seeds"]):
        for k in variants:
            tag=f"{k}_{s}";weight=root/"models"/(tag+".pt");r=json.loads(weight.with_suffix(".json").read_text())
            assert r["weights"]==sha(weight)and r["protocol"]==sha(root/"protocol.json")
            assert r["batch_schedule"]==batches.setdefault(str(s),r["batch_schedule"])
            state[tag]=r["weights"]
    d=dict(phase=phase,variants=variants,weights=state,protocol=sha(root/"protocol.json"),code={f:sha(root/"code"/f)for f in ("actor.py","native.py","data.py","vector.py")},
           weights_source="One of four prespecified source-validation checkpoints.",sensor="Exterior RGB only at inference, nominal native control tick, measured 8-D state, previous applied 7-D action, language. All target-aware simulator fields read only after termination.",
           camera=sha(Path(os.environ["INERTIA_V1C"])),source_recorder=sha(inputref/"native_probe.py"),native_server=sha(inputref/"sim_server.py"),
           parity=sha(root/"camera_parity.json"),device=torch.cuda.get_device_name(),budget="One ACT proposal per ten actually applied controls, cap at native goal/horizon.")
    if p.exists():assert json.loads(p.read_text())==d
    else:
        assert not list((root/"native").glob("*_"+variants[0]+"_*.npz"))
        atomic_json(p,d)


@torch.inference_mode()
def parity(root):
    camera=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]))
    with np.load(root/"inputs/source_pixels.npz")as v:
        x=v["rgb"];expected=v["expected"].astype("f")
    output={}
    for prec in ("bf16","fp32"):
        z=np.concatenate([camera.encode(x[i:i+8],prec)for i in range(0,len(x),8)]).astype("f")
        cos=(z*expected).sum(1)/(np.linalg.norm(z,axis=1)*np.linalg.norm(expected,axis=1))
        singletons=np.stack([camera.encode([frame],prec)[0] for frame in x]).astype("f")
        batch_error=float(abs(z-singletons).max());assert batch_error < .0001, (prec,batch_error)
        output[prec]=dict(batch_peer_max_abs=batch_error,mean_cos=float(cos.mean()),min_cos=float(cos.min()),source_centered_error=float(np.linalg.norm(z-expected)/np.linalg.norm(expected-expected.mean(0))),max_abs=float(abs(z-expected).max()))
    assert output["bf16"]["min_cos"]>.998 and output["bf16"]["source_centered_error"]<.13
    atomic_json(root/"camera_parity.json",dict(frames=len(x),reference=sha(root/"inputs/source_pixels.npz"),precision=output,acquisition="PIL bicubic 224; original v1c global head and 4x4 pooled learned spatial cells; ImageNet RGB normalization; eight-padded evaluation. Selected BF16 with f16 output by source convention."))


def observe_trial(env,cam,actor,root,tag,c,obs,lockhash,controller=Controller,weight_hash=None):
    task=cam.ids[cam.clean(obs["task"])];language=cam.language[task]
    start=[env.fingerprint(),array_hash(obs["img"]),array_hash(obs["wrist"]),array_hash(obs["state"])]
    policy=controller(actor,language)
    trace={k:[]for k in ("img","q","a","z","launch","memory","proposal","rgb","frames")}
    for tick in range(obs["max_steps"]):
        digest=array_hash(obs["img"])
        z=yield obs["img"]
        cmd,mem=policy.step(z,obs["state"],tick)
        trace["img"].append(digest);trace["q"].append(obs["state"].copy());trace["a"].append(cmd);trace["z"].append(z)
        if mem is not None:
            trace["launch"].append(tick);trace["memory"].append(mem[0].half().cpu().numpy());trace["proposal"].append(policy.plan.copy())
        if tick%8==0:trace["rgb"].append(obs["img"][::2,::2].copy());trace["frames"].append(tick)
        result=yield cmd;obs.update(result)
        if result["done"]:break
    trace["frames"].append(tick+1);trace["rgb"].append(obs["img"][::2,::2].copy())
    env._send({"cmd":"end_metrics"});ground=env._recv();fields={k:np.asarray(v,dtype=np.float32 if k in ("rise","pos","pad","center")else bool)for k,v in ground["fields"].items()}
    assert all(len(v)==tick+2 for v in fields.values())
    data=dict(**c,**trace,**fields,actor=tag,checkpoint=weight_hash or sha(root/"models"/(tag+".pt")),lock=lockhash,steps=tick+1,success=bool(obs["success"]),
              task_name=obs["task"],task_index=task,start=start,end=env.fingerprint(),end_state=obs["state"],end_img=array_hash(obs["img"]),
              goals=json.dumps(ground["goals"]),objects=np.array(ground["objects"],dtype=str),fixtures=np.array(ground["fixtures"],dtype=str),
              terminals=np.array(ground["terminals"],int),receivers=np.array(ground["receivers"],int))
    if hasattr(policy,"measurements"):data.update(policy.measurements())
    return data


def trial(env,cam,actor,root,tag,c,cache,lockhash):
    obs=env.fresh_reset(c["suite"],c["task"],c["init"])
    record=observe_trial(env,cam,actor,root,tag,c,obs,lockhash)
    frame=next(record)
    while True:
        digest=array_hash(frame)
        if digest not in cache:cache[digest]=cam.encode([frame])[0]
        action=record.send(cache[digest])
        try:frame=record.send(env.step(action))
        except StopIteration as complete:return complete.value


@torch.inference_mode()
def rollout(root,phase,lane,lanes,port):
    lockfile=root/"locks"/(phase+".json");spec=json.loads((root/"protocol.json").read_text());frozen=json.loads(lockfile.read_text())
    for k,h in frozen["code"].items():assert sha(root/"code"/k)==h
    cam=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]));actors={}
    for tag,h in frozen["weights"].items():
        p=root/"models"/(tag+".pt");assert sha(p)==h;actors[tag]=read_actor(p)
    sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    env=Sim(port=port,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"sim_{phase}_{lane}.log"))
    try:
        for idx,c in enumerate(spec["cases"]):
            if idx%lanes!=lane:continue
            cache={};ref=None
            for tag,policy in actors.items():
                name=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}"
                dest=root/"native"/(name+".npz")
                if dest.exists():continue
                data=trial(env,cam,policy,root,tag,c,cache,sha(lockfile))
                if ref is None:ref=data["start"]
                assert ref==data["start"],name
                tmp=dest.with_suffix(".part")
                with tmp.open("wb")as o:np.savez_compressed(o,**data)
                tmp.replace(dest);print(name,data["steps"],int(data["success"]),flush=True)
    finally:env.close()
    (root/"locks"/f"{phase}_{lane}.complete").write_text("complete\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("parity","lock","run"));p.add_argument("root",type=Path);p.add_argument("--phase");p.add_argument("--variants",nargs="+");p.add_argument("--seeds",type=int,nargs="+");p.add_argument("--lane",type=int,default=0);p.add_argument("--lanes",type=int,default=4);p.add_argument("--port",type=int,default=22550);a=p.parse_args()
    if a.command=="parity":parity(a.root)
    elif a.command=="lock":lock(a.root,a.phase,a.variants,a.seeds)
    else:rollout(a.root,a.phase,a.lane,a.lanes,a.port)
