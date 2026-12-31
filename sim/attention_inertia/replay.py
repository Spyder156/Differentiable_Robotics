"""Reconstruct the two discordant pilot starts and verify their camera and goal histories."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sim_client import Sim

ROOT=Path("/workspace/attention_inertia")
def sha(arr):return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

def main():
    dst=ROOT/"replay";dst.mkdir(exist_ok=True);scores={}
    env=Sim(30592,venv="/opt/aktok_recovery_sim/venv/bin/python",server="/workspace/attention_native/code/sim_server.py",log=str(ROOT/"replay_env.log"))
    try:
        for layout in (17,38):
            for arm in ("stock","frozen","joint"):
                name=f"10_8_{layout}_{arm}"
                with np.load(ROOT/"native"/(name+".npz")) as f:
                    tape=f["actions"];expected=f["initial"].tolist()
                    obs=env.fresh_reset("10",8,layout)
                    if [env.fingerprint(),*(sha(obs[k]) for k in ("img","wrist","state"))]!=expected:raise ValueError("Different initial state")
                    q=[];front=[];wrist=[];ticks=[];frames=f["frames"]
                    for t in range(len(tape)+1):
                        q.append(obs["state"])
                        if t%4==0 or t==len(tape):
                            front.append(obs["img"]);wrist.append(obs["wrist"]);ticks.append(t)
                        if t%8==0 and t<len(tape):
                            assert np.array_equal(obs["img"],frames[t//8,0]) and np.array_equal(obs["wrist"],frames[t//8,1])
                        if t<len(tape):obs=env.step(tape[t])
                    if [sha(obs[k]) for k in ("img","wrist","state")]!=f["terminal"].tolist():raise ValueError("Terminal replay differs")
                    env.fresh_reset("10",8,layout);assert env.fingerprint()==expected[0]
                    labels=env.replay_goals(tape);flags=np.asarray(labels["flags"])
                    assert len(flags)==len(q) and bool(labels["done"])==bool(f["success"]) and labels["q_digest"]==sha(np.array(q[:-1]))
                    path=dst/(name+".npz")
                    with path.with_suffix(".part").open("wb") as out:
                        np.savez_compressed(out,front=front,wrist=wrist,ticks=ticks,q=q,flags=flags,clauses=json.dumps(labels["goals"]),prompt=f["prompt"],success=f["success"])
                    path.with_suffix(".part").replace(path)
                    scores[name]=dict(steps=len(tape),success=bool(f["success"]),clauses=labels["goals"],terminal=flags[-1].tolist(),
                        first=[int(np.flatnonzero(a)[0]) if a.any() else None for a in flags.T],last=[int(np.flatnonzero(a)[-1]) if a.any() else None for a in flags.T])
                    print(name,scores[name],flush=True)
        (dst/"verified.json").write_text(json.dumps(scores,indent=2))
    finally:env.close()
if __name__=="__main__":main()
