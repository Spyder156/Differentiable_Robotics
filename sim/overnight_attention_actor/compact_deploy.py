"""Prospective matched deployment of the two conditioned visual streams and untouched ACT."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,fcntl,json,os,sys
import numpy as np
import torch
from compact import FullMotor,Projection,RegionalController,load_stream
from actor import Config
from native import Camera,Controller,atomic_json,observe_trial,read_actor
from register import sha
from vector import store

@torch.inference_mode()
def run(root,seed,width,port,only=None):
    permit=(Path(__file__).resolve().parents[1]/"secondary_native.mutex").open("a")
    fcntl.flock(permit,fcntl.LOCK_EX)
    study=root/"camera_study";protocol=study/"protocol.json";spec=json.loads(protocol.read_text());tags=spec["actors"]
    base=root/"models"/f"causal_{seed}.pt";weights={k:(base if k=="frozen_full"else study/"models"/f"{k}_{seed}.pt") for k in tags}
    lock=study/"locks"/f"seed{seed}.json"
    receipts=[json.loads(p.with_suffix(".json").read_text())for k,p in weights.items()if k!="frozen_full"]
    assert all(w["parent"]==sha(base) and w["protocol"]==(spec["source_reference"] if "source_reference" in spec and w["representation"]=="original_cells" else sha(protocol)) for w in receipts)
    assert len({w["source_schedule"]for w in receipts})==1
    for k,p in weights.items():assert sha(p)==json.loads(p.with_suffix(".json").read_text())["weights"]
    signature=dict(seed=seed,protocol=sha(protocol),parent=sha(base),weights={k:sha(p)for k,p in weights.items()},camera=sha(study/"assets/selected.pt"),projection=sha(study/"assets/projections.npz"),stream=sha(study/"assets/motion.py"),parity=sha(study/"stream_parity.json"),
              code={k:sha(root/"code"/k)for k in ("actor.py","native.py","vector.py","compact.py","compact_deploy.py")})
    if lock.exists():assert json.loads(lock.read_text())==signature
    else:atomic_json(lock,signature)
    torch.set_float32_matmul_precision("highest");sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    cam=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]));proj=Projection(study/"assets/projections.npz")
    temporal=load_stream(root)
    def new_stream():
        from motion import Stream
        return Stream(temporal.model)
    pool=ThreadPoolExecutor(width)
    def new(i):return Sim(port=port+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"camera_native_{i}.log"))
    envs=list(pool.map(new,range(width)))
    try:
        for k in tags:
            if only and k!=only:continue
            tag=f"{k}_{seed}";path=weights[k]
            if k=="frozen_full":actor=read_actor(base);controller=Controller
            else:
                ck=torch.load(path,map_location="cuda",weights_only=True);actor=FullMotor(Config(**ck["config"])).cuda().eval();actor.load_state_dict(ck["state"])
                def controller(a,l):return RegionalController(a,l,proj,new_stream() if k=="learned_cells"else None)
            queue=[]
            for c in spec["cases"]:
                name=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}";out=study/"native"/(name+".npz")
                if not out.exists():queue.append((c,out))
            for j in range(0,len(queue),width):
                jobs=queue[j:j+width]
                def reset(it):
                    i,(c,_)=it;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
                obs=list(pool.map(reset,enumerate(jobs)))
                rec={i:observe_trial(envs[i],cam,actor,root,tag,c,x,sha(lock),controller,signature["weights"][k])for i,((c,_),x)in enumerate(zip(jobs,obs))}
                frames={i:next(g)for i,g in rec.items()}
                while frames:
                    ids=list(frames);z=cam.encode([frames[i]for i in ids]);commands=[rec[i].send(f)for i,f in zip(ids,z)]
                    results=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,commands)))
                    for i,ob in zip(ids,results):
                        try:frames[i]=rec[i].send(ob)
                        except StopIteration as end:
                            data=end.value;store(jobs[i][1],data);print(tag,jobs[i][1].stem,data["steps"],int(data["success"]),flush=True);del frames[i]
    finally:list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (study/"locks"/f"seed{seed}.complete").write_text("complete\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--width",type=int,default=6);p.add_argument("--port",type=int,default=22600);p.add_argument("--only");a=p.parse_args();run(a.root,a.seed,a.width,a.port,a.only)
