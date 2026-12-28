"""Fresh physical test for the appearance-plus-innovation hypothesis, with unseen combined controls."""
import argparse,copy,json,os
from pathlib import Path
import numpy as np
from streams import write,digest,wait
from native import restore,rgb,save
from sim_client import Sim

def register(root):
    base=root/"results/product";base.mkdir(exist_ok=True);main=json.loads((root/"results/servo/protocol.json").read_text())
    cases=[]
    for src in main["cases"]:
        q=copy.deepcopy(src);i=9 if q["init"]==16 else 33
        q["key"]=q["key"].rsplit("i",1)[0]+"i"+str(i);q["init"]=i;q.pop("goals");cases.append(q)
    commands=main["commands"];amp=.18/(2**.5)
    for x,y,g in ((1,1,-1),(-1,1,-1),(1,-1,1),(-1,-1,1)):
        commands.append([x*amp,y*amp,0,0,0,0,g])
    commands.append([0,0,.18,0,0,0,1])
    p=base/"protocol.json";design=dict(cases=cases,commands=commands,horizons=[4,8],source="956 source demonstrations and 192 registered measured source forks; 261 demonstrations and 60 states in six whole source-calibration tasks; test starts/labels never enter tuning. Original camera prior exposure separately declared.",
        reason="Added following the previously measured camera-only hand vs jaw tradeoff on 40 test states. New independent 48 starts (24 tasks, init9/33) selected before inspecting any of these images or outcomes. Includes cardinal controls and five unseen diagonal/coupled commands for continuous physical estimates. Report all attempted starts and hash the common reset and launch state. Hold last command entirely out of primary branch comparison.",
        arms=["static","literal","ordinary","innovation"],representation="Every arm retains the original frozen global and sixteen 32-D patch vectors literally as the first 32 coordinates. Second 32 per region are zero, literal finite step, matched ordinary attention or learned prediction-error with a strictly past action/timing model. A fixed common source readout learns effects from all coordinates; no body-specific routing rule. Three seeds and common source schedules.")
    if p.exists():assert json.loads(p.read_text())==design
    else:write(p,design)

def run(root,part):
    base=root/"results/product";plan=json.loads((base/"protocol.json").read_text());commands=np.asarray(plan["commands"],np.float32);out=root/"product_data";out.mkdir(exist_ok=True)
    os.environ.update(MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",LIBERO_CONFIG_PATH="/workspace/sim/cfg",PYTHONPATH="/workspace/sim/LIBERO",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sim=Sim(port=22830+part,server=str(root/"code/sim_server.py"),log=str(base/f"sim_{part}.log"))
    try:
        for c in plan["cases"][part::2]:
            p=out/(c["key"]+".npz")
            if p.exists():continue
            hist=None;imgs=[];states=[];basehash=None
            for j,cmd in enumerate(commands):
                init=restore(sim,root,c,commands);hashes=(init["initial"],init["fork"])
                if hist is None:hist=init["history"];basehash=hashes;past=init["past"];q0=init["history_q"][-1]
                else:assert basehash==hashes and np.array_equal(hist,init["history"]),(c["key"],j,hashes,basehash)
                qq=[];frames=[]
                for t in range(8):
                    obs=sim.step(cmd);qq.append(obs["state"])
                    if t in (3,7):frames.append(rgb(obs["img"]))
                imgs.append(frames);states.append(qq)
            save(p,history=hist,end=np.asarray(imgs),q=np.asarray(states),q0=q0,past=past,commands=commands,initial=basehash[0],fork=basehash[1])
            print("new physical branches",c["key"],len(commands),flush=True)
    finally:sim.close()
    write(base/f"capture_{part}.json",dict(records={c["key"]:digest(out/(c["key"]+".npz")) for c in plan["cases"][part::2]}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["register","capture"]);p.add_argument("--part",type=int,default=0);a=p.parse_args()
    if a.mode=="register":register(a.root)
    else:run(a.root,a.part)
