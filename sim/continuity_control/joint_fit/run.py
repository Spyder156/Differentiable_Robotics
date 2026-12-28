"""Deploy the selected shared ACTs, transferring weights through RAM rather than shared pod disk."""
from collections import deque
from pathlib import Path
import argparse
import hashlib
import io
import json
import struct
import sys

import numpy as np
import torch


def weights(study,lock):
    from policy import Actor
    loaded={}
    for name,hashed in sorted(lock["weights"].items()):
        prefix=sys.stdin.buffer.read(8)
        if len(prefix)!=8:raise EOFError("Incomplete motor transfer")
        data=sys.stdin.buffer.read(struct.unpack("!Q",prefix)[0])
        assert hashlib.sha256(data).hexdigest()==hashed,(name,"weight identity")
        actor=Actor().eval().cuda()
        actor.load_state_dict(torch.load(io.BytesIO(data),weights_only=True,map_location="cuda"))
        loaded[name]=actor
    return loaded


def send_weights(root):
    lock=json.loads((root/"native_lock.json").read_text())
    out=sys.stdout.buffer
    for name,hashed in sorted(lock["weights"].items()):
        data=(root/"models"/(name+".pt")).read_bytes()
        assert hashlib.sha256(data).hexdigest()==hashed
        out.write(struct.pack("!Q",len(data)));out.write(data);out.flush()


def freeze(root):
    spec=json.loads((root/"protocol.json").read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    hashed={};inits={};sampling={}
    for seed in spec["seeds"]:
        for m in spec["modes"]:
            key=f"{m}_{seed}";p=root/"models"/(key+".pt");rec=json.loads(p.with_suffix(".json").read_text())
            assert rec["protocol"]==sha(root/"protocol.json") and rec["steps"]==spec["steps"] and rec["batch"]==spec["batch"]
            assert rec["weight"]==sha(p) and rec["source_design"]==spec["source_design"]
            assert rec["source_init"]==inits.setdefault(seed,rec["source_init"]) and rec["sampled_index_digest"]==sampling.setdefault(seed,rec["sampled_index_digest"])
            assert rec["chosen"]==int(min(rec["validation"],key=rec["validation"].get))
            hashed[key]=rec["weight"]
    lock=dict(weights=hashed,initializations=inits,sampled_minibatches=sampling,protocol=sha(root/"protocol.json"),
              code={k:sha(root/"code"/k)for k in ("run.py","server.py","native_probe.py","fit.py","train_actor.py")},
              frozen_before_native=not any((root/"native").glob("*.npz")))
    dst=root/"native_lock.json"
    if dst.exists():
        old=json.loads(dst.read_text());assert old["weights"]==hashed and old["code"]==lock["code"]
    else:
        assert lock["frozen_before_native"];dst.write_text(json.dumps(lock,indent=2)+"\n")


@torch.inference_mode()
def run(args):
    root=args.root;study=root/"joint_fit";sys.path.insert(0,str(root/"inputs"));sys.path.insert(0,str(root/"code"))
    from runner import Motor,digest,emit,checksum,key
    from sim_client import Sim
    spec=json.loads((study/"protocol.json").read_text());lock=json.loads((study/"native_lock.json").read_text())
    assert lock["protocol"]==checksum(study/"protocol.json")and all(checksum(study/"code"/k)==v for k,v in lock["code"].items())
    init=Motor(root,args.assets);actors=weights(study,lock)
    registration=study/"protocol.json"
    if args.supplement:
        assert not args.sentinel
        registration=root/"joint_channels/protocol.json"
        spec=json.loads(registration.read_text())
        assert spec["common_training_protocol"]==lock["protocol"] and spec["native_source"]==checksum(Path(__file__))
    cases=spec["cases"] if not args.sentinel else [dict(suite="spatial",task=0,init=7,seed=11,roster="original_parity")]
    modes=spec["conditions"]if not args.sentinel else ["original_ema_ema","original_ema_raw"]
    env=Sim(port=args.port,server=str(study/"code/server.py"),log=str(study/f"sim_{args.port}.log"))
    try:
        skip=set(args.skip.split(","))
        for i,c in enumerate(cases):
            if i%2!=args.lane:continue
            cache={};first=None
            for cond in modes:
                label=key(c)+"_"+cond
                if label in skip:continue
                source,arm,jaw=cond.split("_");motor_key=f"{arm}_{jaw}_{c['seed']}"
                if source=="ablate":motor_key=f"ema_raw_{c['seed']}"
                model=actors[motor_key] if source in ("trained","ablate") else init.actors[c["seed"],"smooth"]
                ob=env.fresh_reset(c["suite"],c["task"],c["init"]);tid=init.assets.task_id(ob["task"])
                fingerprint=[env.fingerprint(),digest(ob["img"]),digest(ob["wrist"]),digest(ob["state"])]
                if first is None:first=fingerprint
                assert first==fingerprint
                h={"raw":deque(maxlen=6),"ema":deque(maxlen=6)};previous=np.zeros(7,"f");ema=None
                rec={k:[]for k in ("a","q","ticks","img","raw_plan","ema_plan","rgb","frames")}
                for t in range(ob["max_steps"]):
                    raw=init.feature(ob["img"],cache);ema=raw if ema is None else .25*raw+.75*ema
                    for stream,camera in (("ema",ema),("raw",raw)):
                        candidate=init.command(model,camera.half().float(),ob["state"],previous,tid,h[stream],t)
                        if candidate is not None:rec[stream+"_plan"].append(candidate[:10].copy())
                    if t%10==0:rec["ticks"].append(t)
                    a=rec[arm+"_plan"][-1][t%10].copy();a[6]=rec[jaw+"_plan"][-1][t%10,6]
                    rec["a"].append(a);rec["q"].append(ob["state"].copy());rec["img"].append(digest(ob["img"]))
                    if t%8==0:rec["frames"].append(t);rec["rgb"].append(ob["img"][::2,::2].copy())
                    previous=a;result=env.step(a);ob.update(result)
                    if result["done"]:break
                rec["frames"].append(t+1);rec["rgb"].append(ob["img"][::2,::2].copy())
                env._send({"cmd":"end_metrics"});actual=env._recv()
                physical={k:np.asarray(x,dtype=np.float32 if k in ("pad","center","pos","rise")else bool)for k,x in actual["fields"].items()}
                assert all(len(x)==t+2 for x in physical.values())
                emit(label,dict(**c,**rec,**physical,condition=arm+"_"+jaw,mode=cond,
                                actor=lock["weights"][motor_key]if source in ("trained","ablate")else checksum(root/"inputs"/f"ema_{c['seed']}.pt"),
                                protocol=checksum(registration),native_lock=checksum(study/"native_lock.json"),
                                task_name=ob["task"],success=bool(ob["success"]),steps=t+1,start=fingerprint,end=env.fingerprint(),end_q=ob["state"],end_img=digest(ob["img"]),
                                objects=np.asarray(actual["objects"],dtype=str),fixtures=np.asarray(actual["fixtures"],dtype=str),
                                terminals=np.asarray(actual["terminals"],int),receivers=np.asarray(actual["receivers"],int),goals=json.dumps(actual["goals"])))
    finally:env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("run","send","freeze"));p.add_argument("root",type=Path);p.add_argument("--assets",type=Path)
    p.add_argument("--lane",type=int,default=0);p.add_argument("--port",type=int,default=22514);p.add_argument("--sentinel",action="store_true");p.add_argument("--supplement",action="store_true");p.add_argument("--skip",default="")
    args=p.parse_args()
    if args.mode=="send":send_weights(args.root)
    elif args.mode=="freeze":freeze(args.root)
    else:run(args)
