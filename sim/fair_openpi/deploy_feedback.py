"""Apply the two control histories through the same upstream model on the frozen layout."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

from bank import Encoded
from deploy import Policy, Sim, run_batch
from measured_feedback import ARMS, OUT, PARENT, increment, normalize


def main(shard, shards):
    os.environ["BASE_SIM_SERVER"]=str(PARENT/"sim_server.py")
    source=json.loads((PARENT/"native_protocol.json").read_text())["final"]["cases"]
    cases=[]
    for c in source:
        if c["init"]==18:
            cases.append(dict(c,init=27,id=f"{c['suite']}_t{c['task']:02d}_i27_nominal",donor=None))
    assert len(cases)==40
    cases=cases[shard::shards]
    enc=Encoded(json.loads((PARENT/"normalization.json").read_text()))
    while not (OUT/"motion_normalization.json").is_file():time.sleep(5)
    norm=json.loads((OUT/"motion_normalization.json").read_text())
    def measured(current,previous):
        return normalize(increment(current,previous)[0],norm)
    policies={}
    n=4
    envs=[Sim(29800+shard*10+i,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(PARENT/"sim_server.py"),
                log=str(OUT/f"engine{shard}_{i}.log")) for i in range(n)]
    try:
        with ThreadPoolExecutor(n) as executor:
            for seed in (11,22,33):
                dest=OUT/"native"/f"step43200_seed{seed}";dest.mkdir(parents=True,exist_ok=True)
                for arm,mode in ARMS:
                    path=OUT/"runs"/f"{arm}_{seed}"/"step43200.msgpack"
                    while not path.with_suffix(".json").exists():time.sleep(5)
                    if mode not in policies:policies[mode]=Policy(mode,11)
                    policy=policies[mode];policy.load(path)
                    observer=measured if arm.startswith("motion_") else None
                    for rule in (("live","at8") if mode=="turn" else ("live",)):
                        todo=[c for c in cases if not (dest/f"{c['id']}_{arm}_{rule}.npz").is_file()]
                        for start in range(0,len(todo),n):
                            run_batch(policy,enc,envs,executor,todo[start:start+n],dest,rule,measured=observer,variant=arm)
    finally:
        for env in envs:env.close()
    (OUT/f"shard{shard}.complete").touch()


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))

