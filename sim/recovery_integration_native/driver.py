"""Run independent MuJoCo engines and an eight-padded shared camera, streaming every result."""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path

WIRE=os.fdopen(os.dup(sys.stdout.fileno()),"wb",buffering=0)
os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
import numpy as np
import torch
from PIL import Image

ROOT=Path(os.environ["RECOVERY_INTEGRATION"]);sys.path.insert(0,str(ROOT/"actor"))
from native import Camera,Controller,read_actor,parity
from design import ARMS
HORIZON={"10":520,"spatial":220,"object":280,"goal":300}

def h(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def save(name,values):
    buf=io.BytesIO()
    if name.endswith(".json"):
        buf.write((json.dumps(values,indent=2)+"\n").encode())
    else:np.savez_compressed(buf,**values)
    data=buf.getbuffer();sha=hashlib.sha256(data).hexdigest()
    WIRE.write((json.dumps(dict(name=name,sha=sha,size=len(data)))+"\n").encode())
    WIRE.write(data)
    if sys.stdin.buffer.readline().strip().decode()!=sha:raise RuntimeError("HDD receipt missing")

def photo(img):
    return np.asarray(Image.fromarray(img).resize((128,128),Image.Resampling.BICUBIC))

def emit(actor,controller):
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        mem=actor.mix(*controller.batch())
        normalized=actor.plan(mem)[0].float()
    return actor.native(normalized)[0].cpu().numpy()

def fields(keys):return {k:[]for k in keys.split()}

def episode(lane,row,arm,base,actor,cam,checkpoint):
    """Generator exchanges actual images and native commands in chronological order."""
    obs=yield ("reset",dict(cmd="reset",row=row))
    instruction=obs["instruction"];task_id=cam.ids[cam.clean(instruction)]
    initial=obs["initial"];names=obs["names"];target=obs["target"]
    phase=row["phases"];deadline=max(15,5+10*int(np.floor((phase["close"]-6-5)/10+.5)))
    lag=max(10,10*int(np.floor((phase["decision"]-(phase["close"]-6))/10+.5)))
    early=late=None;trigger="unreached"
    chosen=arm.split("_")[0] if arm!="carry" else None
    go=base[chosen] if chosen else None
    ctrl=Controller(actor,cam.language[task_id]);prev=np.zeros(7,np.float32)
    nominal=None;cursor=0;plan_start=-1;started=-1
    trace=fields("z q prev a ticks launch proposal frames rgb wrist physics front_hash wrist_hash q_hash truth_touch truth_grasp truth_rise truth_clauses")
    prefix_obs=deque(maxlen=20);op={}
    for tick in range(HORIZON[row["meta"]["suite"]]+1):
        img=obs["img"];wrist=obs["wrist"];q=obs["q"]
        dig=(obs["physics"],h(img),h(wrist),h(q))
        for key,x in zip(("physics","front_hash","wrist_hash","q_hash"),dig):trace[key].append(x)
        for key,k in (("truth_touch","touch"),("truth_grasp","grasp"),("truth_rise","rise"),("truth_clauses","clauses")):
            trace[key].append(obs[k])
        end=bool(obs["done"]) or tick==HORIZON[row["meta"]["suite"]]
        if tick%8==0 or end:
            trace["frames"].append(tick);trace["rgb"].append(photo(img));trace["wrist"].append(photo(wrist))
        if end:break
        replay=base is not None and (go is None or tick<go)
        if base is not None and (go is None or tick<=go) and tick<len(base["z"]) and dig[1]==base["front_hash"][tick]:
            z=base["z"][tick]
        else:z=yield ("encode",img)
        ctrl.hist.append((z.copy(),q.copy(),prev.copy(),tick))
        if arm=="carry":
            prefix_obs.append((photo(img),photo(wrist),z,q,prev.copy(),tick))
        if replay:
            cmd=base["a"][tick]
            if tick%10==0:
                nominal=base["plans"][tick];plan_start=tick
                trace["launch"].append(tick);trace["proposal"].append(nominal)
            packet=dict(cmd="step",a=cmd.tolist())
        elif go is not None and tick>=go and arm.endswith("retry"):
            if started<0:started=tick
            packet=dict(cmd="retry",age=tick-go)
        else:
            fresh=go is not None and tick==go
            if fresh or tick%10==0:
                if fresh:started=tick
                nominal=emit(actor,ctrl);plan_start=tick
                trace["launch"].append(tick);trace["proposal"].append(nominal)
            cursor=tick-plan_start
            if arm=="carry" and tick%10==5 and tick>=15:
                if early is None:
                    close=prev[6]<0 and bool((nominal[cursor:10,6]>0).any())
                    if close or tick>=deadline:
                        early=tick;late=tick+lag;trigger="queued_close" if close else "reference_deadline"
                stage="early" if tick==early else "late" if tick==late else None
                if stage:
                    vals=list(zip(*prefix_obs))
                    op[stage]=dict(zip(("rgb","wrist","z","q","prev","ticks"),map(np.asarray,vals)))
                    op[stage].update(queued=nominal.copy(),cursor=cursor,launch_tick=plan_start,decision=tick,
                                     instruction=instruction,task_index=task_id,id=row["id"],initial=initial,stage=stage)
            packet=dict(cmd="step",a=nominal[cursor].tolist())
        trace["z"].append(z);trace["q"].append(q);trace["prev"].append(prev);trace["ticks"].append(tick)
        obs=yield ("step",packet)
        prev=np.asarray(obs["applied"],np.float32);trace["a"].append(prev)
    trace={k:np.asarray(v) for k,v in trace.items()}
    if arm=="carry":
        safe=trace.copy()
        keep=("z","q","prev","a","ticks","launch","proposal")
        base={**{k:trace[k]for k in keep},"front_hash":trace["front_hash"],"wrist_hash":trace["wrist_hash"],
              "q_hash":trace["q_hash"],"physics":trace["physics"],"initial":initial,"early":early,
              "late":late if "late" in op else None,"trigger":trigger,
              "plans":dict(zip(trace["launch"],trace["proposal"]))}
        for label,vals in op.items():save(f'{row["split"]}/exposed/{row["id"]}_{label}.npz',vals)
        if row["split"]=="test":
            # Hide endpoint/trajectory length and future observations. Only the maximal genuinely
            # observed decision history is returned. Include preceding native plans for causal lookup.
            last=max((int(v["decision"]) for v in op.values()),default=-1)
            visible={k:safe[k][:last+1]for k in ("z","q","prev","ticks")}
            visible["a"]=safe["a"][:last];mask=safe["launch"]<last
            visible.update(launch=safe["launch"][mask],proposal=safe["proposal"][mask],instruction=instruction,
                           early=-1 if early is None else early,late=-1 if base["late"] is None else base["late"],
                           task_index=task_id,id=row["id"],initial=initial)
            save(f'test/observations/{row["id"]}.npz',visible)
    else:
        early=base["early"];late=base["late"];trigger=base["trigger"]
    matched={}
    count=len(trace["a"]) if arm=="carry" else (len(trace["a"]) if go is None else min(len(trace["a"]),go))
    for k in ("q_hash","front_hash","wrist_hash","physics"):
        a=trace[k][:count+1];b=base[k][:count+1]
        matched[k]=int(np.count_nonzero(a!=b)) if len(a)==len(b) else -1
    n=min(count,len(base["a"]))
    matched["applied"]=int(np.count_nonzero(np.any(trace["a"][:n]!=base["a"][:n],axis=1))) if n else 0
    matched["initial"]=int(base["initial"]!=initial)
    receipt=dict(**trace,id=row["id"],arm=arm,task_name=row["task_name"],task_index=task_id,instruction=instruction,
                 early=-1 if early is None else early,late=-1 if late is None else late,fork=started,
                 success=bool(obs["done"]),initial=initial,steps=tick,trigger=trigger,truth_objects=names,truth_target=target,
                 prefix_audit=json.dumps(matched,sort_keys=True),prefix_controls=count,actor_sha256=checkpoint)
    d="source/branches" if row["split"]=="source" else "test/sealed"
    save(f'{d}/{row["id"]}_{arm}.npz',receipt)
    return base

def case(lane,row,actor,cam,checkpoint):
    base=None
    for arm in ARMS:
        result=yield from episode(lane,row,arm,base,actor,cam,checkpoint)
        if arm=="carry":base=result
    print("archived",row["split"],row["id"],flush=True,file=sys.stderr)

class Engine:
    def __init__(self,index):
        self.socket=ROOT/f"env_{os.getpid()}_{index}.sock"
        env=dict(os.environ,MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",LIBERO_CONFIG_PATH="/workspace/sim/cfg",
                 ACQUISITION_ROOT=str(ROOT/"reference"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        self.proc=subprocess.Popen(["/workspace/sim/venv/bin/python","-u",str(ROOT/"study/environment.py"),str(self.socket)],env=env,stdout=sys.stderr,stderr=sys.stderr,stdin=subprocess.DEVNULL)
    def connect(self):
        while not self.socket.exists():
            if self.proc.poll() is not None:raise RuntimeError(f"native environment exited ({self.proc.returncode})")
            time.sleep(.05)
        self.conn=Client(str(self.socket),family="AF_UNIX")
    def close(self):
        if hasattr(self,"conn"):
            try:self.conn.send({"cmd":"quit"});self.conn.close()
            except (EOFError,OSError):pass
        self.proc.terminate();self.proc.wait()
        self.socket.unlink(missing_ok=True)

def run(args):
    proto=json.loads((ROOT/"protocol.json").read_text());weights=ROOT/"bidi_11.pt"
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==proto["actor_sha256"]
    checkpoint=Path(os.environ["INERTIA_V1C"])
    if args.parity:
        parity(ROOT);save("camera_parity.json",json.loads((ROOT/"camera_parity.json").read_text()))
    cam=Camera(ROOT/"inputs",checkpoint);actor=read_actor(weights)
    done=set((ROOT/args.resume).read_text().splitlines()) if args.resume else set()
    rows=[r for r in proto["rows"] if r["id"] not in done and (not args.split or r["split"]==args.split)]
    if args.count:rows=rows[:args.count]
    it=iter(rows);eng=[Engine(i)for i in range(min(args.width,len(rows)))];workers={}
    try:
        for e in eng:e.connect()
        def assign(i):
            row=next(it,None)
            if row is None:workers.pop(i,None);return
            work=case(i,row,actor,cam,proto['actor_sha256'])
            workers[i]=[work,next(work)]
        for i in range(len(eng)):assign(i)
        while workers:
            native=[i for i,(_,v)in workers.items() if v[0]!="encode"]
            enc=[i for i,(_,v)in workers.items() if v[0]=="encode"]
            for i in native:eng[i].conn.send(workers[i][1][1])
            outputs={}
            for start in range(0,len(enc),8):
                subset=enc[start:start+8];z=cam.encode([workers[i][1][1] for i in subset])
                outputs.update(zip(subset,z))
            for i in native:outputs[i]=eng[i].conn.recv()
            for i,value in outputs.items():
                work=workers[i][0]
                try:workers[i][1]=work.send(value)
                except StopIteration:assign(i)
    finally:
        for e in eng:e.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--width",type=int,default=8);p.add_argument("--split");p.add_argument("--count",type=int);p.add_argument("--resume");p.add_argument("--parity",action="store_true")
    run(p.parse_args())
