"""Run the coherent and shuffled fragment policies from identical, fully observed native states."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,fcntl,json,os,sys
import numpy as np
import torch
from native import Camera,Controller,atomic_json,observe_trial,read_actor
from fragments import FragmentController,Projection,Recall,STAGES,register
from vector import store
from register import sha


@torch.inference_mode()
def run(root,seed,width,port):
    permit=(Path(__file__).resolve().parents[1]/"secondary_native.mutex").open("a")
    fcntl.flock(permit,fcntl.LOCK_EX)
    study,spec=register(root);parent=root/"models"/f"causal_{seed}.pt";base=read_actor(parent)
    weights={k:parent if k=="frozen_full"else study/"models"/f"{k}_{seed}.pt"for k in STAGES}
    rec=[json.loads(weights[k].with_suffix(".json").read_text())for k in STAGES[1:]]
    assert len({r["batch_schedule"]for r in rec})==len({r["source"]for r in rec})==1 and all(r["parent"]==sha(parent)for r in rec)
    sig=dict(weights={k:sha(w)for k,w in weights.items()},protocol=sha(study/"protocol.json"),seed=seed,source=rec[0]["source"],code={k:sha(root/"code"/k)for k in ("fragments.py","fragment_deploy.py","native.py","vector.py","actor.py")},projection=sha(root/"camera_study/assets/projections.npz"))
    lock=study/"locks"/f"s{seed}.json"
    if lock.exists():assert json.loads(lock.read_text())==sig
    else:atomic_json(lock,sig)
    torch.set_float32_matmul_precision("highest");sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    cam=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]));proj=Projection(root/"camera_study/assets/projections.npz");pool=ThreadPoolExecutor(width)
    def new(i):return Sim(port=port+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"fragment_native_{i}.log"))
    envs=list(pool.map(new,range(width)))
    try:
        for kind in STAGES:
            tag=f"{kind}_{seed}";factory=Controller
            if kind!="frozen_full":
                recall=Recall(weights[kind])
                def factory(actor,lang):return FragmentController(actor,lang,proj,recall)
            pending=[]
            for c in spec["cases"]:
                dest=study/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
                if not dest.exists():pending.append((c,dest))
            for j in range(0,len(pending),width):
                batch=pending[j:j+width]
                def reset(it):
                    i,(c,_)=it;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
                obs=list(pool.map(reset,enumerate(batch)))
                streams={i:observe_trial(envs[i],cam,base,root,tag,c,x,sha(lock),factory,sig["weights"][kind])for i,((c,_),x)in enumerate(zip(batch,obs))}
                frames={i:next(g)for i,g in streams.items()}
                while frames:
                    ids=list(frames);z=cam.encode([frames[i]for i in ids]);cmd=[streams[i].send(v)for i,v in zip(ids,z)]
                    outcomes=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,cmd)))
                    for i,ob in zip(ids,outcomes):
                        try:frames[i]=streams[i].send(ob)
                        except StopIteration as end:
                            data=end.value;store(batch[i][1],data);print(batch[i][1].stem,data["steps"],int(data["success"]),flush=True);del frames[i]
    finally:list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (study/"locks"/f"s{seed}.complete").write_text("complete\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--width",type=int,default=5);p.add_argument("--port",type=int,default=22630);a=p.parse_args();run(a.root,a.seed,a.width,a.port)
