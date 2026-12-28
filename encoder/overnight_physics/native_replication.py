"""Repeat the temporal-encoder servo on additional training seeds with identical native starting states."""
import argparse,copy,json,os
from pathlib import Path
import torch
import native
from streams import write,digest,wait
from servo_head import main as fit_heads

def run(root,mode,part):
    directory=root/"results/servo";primary=json.loads((directory/"protocol.json").read_text())
    selected=[dict(r,goals=r["goals"][:2]) for r in primary["cases"] if r["init"]==16];arms=["attention","attention_physical","displacement","observer"]
    lock=directory/"replication_protocol.json"
    plan=dict(cases=selected,test_arms=arms,commands=primary["commands"],seeds=[22,33],scope="Additional seed replication on 24 native tasks × init16 × planar and reach/close goals, all four temporal encoders, same physical inputs, readout fitting, four calls and exact initial fingerprints as seed11. Reuse seed11 identical frame-local original and reference arms when reporting; exclude all tasks' second start and third goal consistently. Selected prior to scoring primary native outcomes.")
    if mode=="register":
        if lock.exists():assert json.loads(lock.read_text())==plan
        else:write(lock,plan)
        return
    wait(lock)
    if mode=="fit":
        for seed in plan["seeds"]:fit_heads(root,seed)
        return
    from sim_client import Sim
    os.environ.update(MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",LIBERO_CONFIG_PATH="/workspace/sim/cfg",PYTHONPATH="/workspace/sim/LIBERO",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    wait(directory/"native_11"/f"shard_{part}.json")
    for seed in plan["seeds"]:
        wait(directory/f"source_lock_{seed}.json")
        port=22710+part
        sim=Sim(port=port,server=str(root/"code/sim_server.py"),log=str(directory/f"sim_replication_{part}.log"))
        try:native.deploy(sim,root,plan,part,2,seed)
        finally:sim.close()
        print("additional native camera seed",seed,part,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["register","fit","deploy"]);p.add_argument("--part",type=int,default=0);a=p.parse_args();torch.set_num_threads(1);run(a.root,a.mode,a.part)
