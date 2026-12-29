"""Control historical-token selection with a complete separate native layout of the same task."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

from recall import Camera,Recalled,observe_trial,read,read_actor,sealed,sha,store


def register(root):
    study=root/"yoked";study.mkdir(exist_ok=True)
    for name in ("native","logs"):
        (study/name).mkdir(exist_ok=True)
    cases=[dict(suite=u,task=i,init=n,exposure="unseen" if u=="10" else "familiar") for u in ("spatial","object","goal","10") for i in (2,8) for n in (20,38)]
    p=study/"protocol.json"
    if p.exists():
        initial=read(p)["primary_files_present_at_registration"]
    else:
        assert not list((study/"native").glob("*.npz"))
        initial=sorted(f.name for f in (root/"native").glob("*.npz"))
    design=dict(cases=cases,seeds=[11,22,33],primary_files_present_at_registration=initial,parent_program=sha(root/"code/recall.py"),program=sha(Path(__file__)),
        donor="Use the three most attended historical slots from the ordinary policy on the other registered initialization of this very instruction and training seed. Match the observed native control tick; after the donor terminates keep its last available mask. This same-task and same-device control has the same observation rate, horizon and three revised tokens. The imported variable is only a set of three slot indices. It receives no donor images, actions or goal outcomes.",
        endpoint="Pair native goals with the three-slot attention policy on the same physical initialization. Independently verify every selected slot against the donor's recorded ordinary decoder attention. Record whether masks differed while sensor histories remained common. This supplementary protocol is fixed before any yoked recipient runs. The manifest records ordinary primary files already present at registration. No primary goal scores determine this rule.")
    sealed(p,design);return design


@torch.inference_mode()
def run(root,width=4):
    spec=register(root);study=root/"yoked";assert (root/"native.complete").is_file()
    torch.set_float32_matmul_precision("highest")
    sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    cam=Camera(root/"inputs",root/"original_camera.pt");pool=ThreadPoolExecutor(width)
    envs=list(pool.map(lambda i:Sim(port=23850+i,server=str(root/"inputs/server.py"),log=str(study/"logs"/f"sim_{i}.log")),range(width)))
    try:
        for seed in spec["seeds"]:
            w=root/"models"/f"bidi_{seed}.pt";actor=read_actor(w);wh=sha(w)
            jobs=[]
            for c in spec["cases"]:
                path=study/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_yoked_{seed}.npz"
                if not path.exists():jobs.append((c,path))
            for j in range(0,len(jobs),width):
                pack=jobs[j:j+width]
                observations=list(pool.map(lambda pair:envs[pair[0]].fresh_reset(pair[1][0]["suite"],pair[1][0]["task"],pair[1][0]["init"]),enumerate(pack)))
                gens={};frames={};hashes={}
                for i,((c,_),obs) in enumerate(zip(pack,observations)):
                    other=58-c["init"]
                    source=root/"native"/f"{c['suite']}_t{c['task']:02d}_i{other:02d}_full_{seed}.npz"
                    hashes[i]=(source.name,sha(source))
                    with np.load(source) as f:
                        assert int(f["init"])==other and int(f["task"])==c["task"] and f["task_name"].item()==obs["task"]
                        mask=(-f["decoder_attention"]).argsort(axis=-1,kind="stable")[:,:3]
                        assert np.array_equal(f["launch"],np.arange(0,int(f["steps"]),10))
                    def factory(a,l,m=mask.tolist(),ep=other):return Recalled(a,l,"donor",{"slots":m},ep)
                    gens[i]=observe_trial(envs[i],cam,actor,root,"yoked_"+str(seed),c,obs,sha(study/"protocol.json"),factory,wh)
                    frames[i]=next(gens[i])
                while frames:
                    ids=list(frames);z=cam.encode([frames[i] for i in ids]);cmds=[gens[i].send(v) for i,v in zip(ids,z)]
                    advanced=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,cmds)))
                    for i,obs in zip(ids,advanced):
                        try:frames[i]=gens[i].send(obs)
                        except StopIteration as done:
                            out=done.value;out.update(donor_native=hashes[i][0],donor_native_sha256=hashes[i][1])
                            store(pack[i][1],out);del frames[i];print(pack[i][1].stem,int(out["success"]),flush=True)
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (study/"native.complete").write_text("48 native same-task donor trajectories.\n")


if __name__=="__main__":
    p=Path(sys.argv[1])
    if "--register" in sys.argv:register(p)
    else:run(p)
