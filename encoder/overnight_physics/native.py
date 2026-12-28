"""Paired fresh-state LIBERO deployment. Hidden physical measurements are used only for evaluation."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from motion import Stream
from servo_head import load,singleton,feature,predict,choices
from streams import FrameReader,wait,write,digest


def rgb(image):
    return np.asarray(Image.fromarray(image).resize((224,224),Image.Resampling.BICUBIC))


def photo_hash(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def save(path,**rows):
    file=path.with_suffix(".partial")
    with file.open("wb") as fp:np.savez_compressed(fp,**rows)
    file.replace(path)


def restore(sim,root,case,control):
    with np.load(root/"source/compact/episodes"/case["donor"]) as d:base=d["a"][:case["prefix_ticks"]]
    a=np.concatenate([base,np.repeat(control[:1],4,axis=0)])
    st=sim.fresh_reset(case["suite"],case["task"],case["init"]);initial=sim.fingerprint()
    frames=[];q=[]
    for j,u in enumerate(a):
        o=sim.step(u)
        if len(a)-j-1 in (0,4,8,12):frames.append(rgb(o["img"]));q.append(o["state"])
    return dict(initial=initial,fork=sim.fingerprint(),history=np.stack(frames),history_q=np.stack(q),past=a[-12:],text=st["task"])


def run_capture(sim,root,plan,part,total):
    out=root/"results/servo/targets";out.mkdir(exist_ok=True)
    cmd=np.array(plan["commands"],dtype=np.float32)
    for nr,c in enumerate(plan["cases"]):
        if nr%total!=part:continue
        for g,spec in enumerate(c["goals"]):
            path=out/f"{c['key']}_g{g}.npz"
            if path.exists():continue
            init=restore(sim,root,c,cmd);states=[];frames=[]
            for u,dt in zip(spec["actions"],spec["dt"]):
                for _ in range(dt):
                    o=sim.step(cmd[u]);states.append(o["state"])
                frames.append(rgb(o["img"]))
            save(path,**init,target_frames=np.stack(frames),q=np.stack(states),controls=cmd[np.repeat(spec["actions"],spec["dt"])])
        print("Targets",nr,c["key"],flush=True)
    write(out/f"part_{part}.json",dict(shard=part,cases=len(plan["cases"][part::total]),protocol=digest(root/"results/servo/protocol.json")))


class Controller:
    def __init__(self,root,method,seed,reader):
        self.model=load(root,method,seed);self.stream=Stream(self.model);self.reader=reader
        self.cfg=torch.load(root/"results/servo/heads"/f"{method}_{seed}.pt",weights_only=True,map_location="cuda")

    @torch.inference_mode()
    def begin(self,history,actions,goal):
        self.stream.reset();zs=self.reader(np.concatenate([history,goal[None]]))
        self.goal=singleton(self.model,torch.tensor(zs[-1],device="cuda").float())
        self.tick=0
        for j,x in enumerate(zs[:-1]):
            self.zraw=torch.tensor(x,device="cuda").float()
            self.z=self.stream.update(self.zraw,j*4/20,actions[(j-1)*4:j*4] if j else None)
        self.tick=12

    @torch.inference_mode()
    def select(self,dt):
        inp=feature(self.z,singleton(self.model,self.zraw),self.goal,self.cfg["projection"])
        cfg=self.cfg["horizons"][(4,8).index(dt)]
        p=predict(inp,cfg["head"]);return int(choices(p,cfg["effects"])),p.cpu().numpy()

    def observe(self,frame,cmd,dt):
        self.tick+=dt;self.zraw=torch.tensor(self.reader(frame),device="cuda").float()
        self.z=self.stream.update(self.zraw,self.tick/20,np.repeat(cmd[None],dt,axis=0))


def deploy(sim,root,plan,part,total,seed,only=""):
    wait(root/"results/servo"/f"source_lock_{seed}.json")
    folder=root/"results/servo"/f"native_{seed}";folder.mkdir(exist_ok=True)
    target=root/"results/servo/targets"
    command=np.array(plan["commands"],dtype=np.float32)
    methods=plan["test_arms"] if not only else only.split(",")
    reader=FrameReader(root);readouts={m:Controller(root,m,seed,reader) for m in methods if m not in ("hold","replay")}
    for i,c in enumerate(plan["cases"]):
        if i%total!=part:continue
        for g,spec in enumerate(c["goals"]):
            name=f"{c['key']}_g{g}";f=target/(name+".npz");wait(f)
            with np.load(f) as ref:
                start_img=ref["history"][-1];goal=ref["target_frames"][-1];target_q=ref["q"][-1]
                refhash=str(ref["fork"]);ih=str(ref["initial"]);history=ref["history"];prev=ref["past"]
            for m in methods:
                dest=folder/f"{name}_{m}.npz"
                if dest.exists():continue
                rr=restore(sim,root,c,command)
                if rr["fork"]!=refhash or rr["initial"]!=ih or not np.array_equal(history,rr["history"]):
                    raise ValueError(("unpaired native start",name,m,refhash,rr["fork"]))
                ctl=readouts.get(m);states=[];camera=[];choices_=[];pred=[];times=[];success=[]
                begin=time.perf_counter()
                if ctl:ctl.begin(rr["history"],rr["past"],goal)
                for block,dt in enumerate(spec["dt"]):
                    t=time.perf_counter()
                    if m=="hold":a=0;p=np.zeros(4)
                    elif m=="replay":a=spec["actions"][block];p=np.zeros(4)
                    else:a,p=ctl.select(dt)
                    times.append(time.perf_counter()-t);choices_.append(a);pred.append(p)
                    for _ in range(dt):
                        oo=sim.step(command[a]);states.append(oo["state"]);success.append(bool(oo["done"]))
                    fr=rgb(oo["img"]);camera.append(fr)
                    if ctl and block<3:ctl.observe(fr,command[a],dt)
                save(dest,initial=ih,fork=refhash,received_camera=photo_hash(start_img),received_goal=photo_hash(goal),target_q=target_q,
                     q=np.stack(states),frames=np.stack(camera),choices=np.array(choices_),estimated_delta=np.array(pred),decision_times=np.array(times),
                     elapsed=time.perf_counter()-begin,done=np.asarray(success),dt=np.array(spec["dt"]),text=rr["text"])
        print("Native",i,c["key"],seed,flush=True)
    write(folder/f"shard_{part}.json",dict(cases=len(plan["cases"][part::total]),methods=methods,seed=seed))


def main(a):
    root=a.root;wait(root/"sim.ready");wait(root/"results/servo/protocol.json")
    from sim_client import Sim
    plan=json.loads((root/"results/servo/protocol.json").read_text())
    os.environ.update(MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",LIBERO_CONFIG_PATH="/workspace/sim/cfg",PYTHONPATH="/workspace/sim/LIBERO",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sim=Sim(port=a.port,server=str(root/"code/sim_server.py"),log=str(root/"results/servo"/f"sim_{a.port}.log"))
    try:
        if a.mode=="capture":run_capture(sim,root,plan,a.part,a.total)
        else:deploy(sim,root,plan,a.part,a.total,a.seed,a.only)
    finally:sim.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["capture","deploy"]);p.add_argument("--port",type=int,required=True);p.add_argument("--part",type=int,default=0);p.add_argument("--total",type=int,default=1);p.add_argument("--seed",type=int,default=11);p.add_argument("--only",default="");a=p.parse_args();torch.set_num_threads(1);main(a)
