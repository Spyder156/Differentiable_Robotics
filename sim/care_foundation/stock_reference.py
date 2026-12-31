"""Released example cadence on the same benchmark starts and deterministic noise tape."""
import json
from pathlib import Path

import numpy as np

from common import Motor, array_sha, write_array
from sim_client import Sim

ROOT=Path(__file__).resolve().parent


def run(env,motor,protocol,suite,task,layout,split):
    out=ROOT/"outputs"/split/"fixed5"/f"{suite}_t{task}_i{layout}.npz"
    if out.exists():
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    obs=env.fresh_reset(suite,task,layout)
    key=f"{suite}/{task}/{layout}/{protocol['draw']}"
    initial=[env.fingerprint(),*(array_sha(obs[k]) for k in ("img","wrist","state"))]
    instruction,horizon=obs["task"],obs["max_steps"]
    actions,front,wrist=[],[],[]
    calls=0
    for t in range(horizon):
        if obs.get("done"):
            break
        if t%5==0:
            plan=motor.plan(obs,instruction,key,t)
            calls+=1
        if t%16==0:
            front.append(obs["img"][::2,::2].copy())
            wrist.append(obs["wrist"][::2,::2].copy())
        a=plan[t%5]
        actions.append(a.copy())
        obs=env.step(a)
    write_array(out,initial=initial,success=bool(obs.get("success")),steps=len(actions),actions=actions,
                calls=calls,ticks=np.asarray([],dtype=int),changed=np.asarray([],dtype=bool),
                front=front,wrist=wrist,instruction=instruction)
    print(split,"fixed5",out.name,int(bool(obs.get("success"))),len(actions),flush=True)


def main():
    protocol=json.loads((ROOT/"protocol.json").read_text())
    split="confirmation" if (ROOT/"confirmation_complete.json").exists() else "test"
    layouts=(json.loads((ROOT/"confirmation.json").read_text())["layouts"] if split=="confirmation" else protocol["splits"][split])
    motor=Motor()
    env=Sim(28722,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"env.log"))
    try:
        for layout in layouts:
            for task in protocol["tasks"]:
                for suite in protocol["suites"]:
                    run(env,motor,protocol,suite,task,layout,split)
        (ROOT/"reference_complete.json").write_text(json.dumps({"split":split,"n":len(layouts)*40},indent=2))
    finally:
        env.close()


if __name__=="__main__":
    main()
