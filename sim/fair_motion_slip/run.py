"""Execute the frozen released motor under its live or clean sibling's clock."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from common import ROOT as TEACHER, Motor, array_sha, sha, write_array
from deploy import observers,run_case
from sim_client import Sim
import torch

ROOT=Path("/workspace/fair_slip")
SOURCE=Path("/workspace/fair_reference")


class Env(Sim):
    def __init__(self,port):
        self.sign=0
        super().__init__(port,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"physics.py"),log=str(ROOT/f"engine{port}.log"))

    def fresh_reset(self,*args):
        obs=super().fresh_reset(*args)
        self._send(dict(cmd="set_pulse",sign=self.sign))
        assert self._recv()
        return obs

    def metrics(self):
        self._send(dict(cmd="pulse_receipt"))
        result=self._recv()
        arrays={k:result.pop(k) for k in ("rise","grasp","finger","pos","clauses")}
        assert result["force_restored"] and result["friction_restored"]
        return dict(physics=json.dumps(result),**arrays)


def replay(env,c,actions):
    obs=env.fresh_reset(c["suite"],c["task"],c["init"])
    initial=[env.fingerprint(),*(array_sha(obs[k]) for k in ("img","wrist","state"))]
    q=[obs["state"]];sig=[]
    for a in actions:
        sig.append([array_sha(obs[k]) for k in ("img","wrist","state")])
        obs=env.step(a);q.append(obs["state"])
        if obs.get("done"):break
    sig.append([array_sha(obs[k]) for k in ("img","wrist","state")])
    return dict(q=q,signatures=sig,initial=initial,success=bool(obs.get("done")),steps=len(q)-1,**env.metrics())


def smoke():
    env=Env(29381);records=[]
    try:
        for path in sorted((TEACHER/"calibration").glob("*.npz")):
            suite,t=path.stem.split("_t");c=dict(suite=suite,task=int(t),init=7)
            with np.load(path) as z:
                plans=z["plans"];actions=np.stack([plans[i-i%8,i%8] for i in range(len(plans))])
            for sign in (0,1):
                env.sign=sign
                r=replay(env,c,actions);phys=json.loads(r["physics"])
                if sign==0:
                    sham=r
                    with np.load(path) as z:
                        assert np.array_equal(np.asarray(r["q"])[:-1],z["q"]),path
                else:
                    pulse=phys["trigger"]
                    limit=pulse+1 if pulse is not None else min(r["steps"],sham["steps"])
                    assert np.array_equal(np.asarray(r["q"])[:limit],np.asarray(sham["q"])[:limit]),path
                records.append(dict(case=c,sign=sign,steps=r["steps"],physics=phys))
        assert any(r["physics"]["applied"] for r in records)
        (ROOT/"smoke.json").write_text(json.dumps(records,indent=2)+"\n")
    finally:env.close()


def native():
    torch.set_num_threads(1);motor=Motor();models=observers()
    thresholds=json.loads((TEACHER/"thresholds.json").read_text())
    lock=json.loads((ROOT/"registration.json").read_text())
    for mode in models:
        assert lock["observer"][mode]==sha(TEACHER/(mode+".pt"))==thresholds[mode]["model_sha"]
    assert sha(TEACHER/"thresholds.json")==lock["thresholds"]
    cases=json.loads((SOURCE/"protocol.json").read_text())["final"]["cases"]
    env=Env(29382)
    try:
        for c in cases:
            if c["suite"] not in ("object","spatial"):continue
            for mode in ("fixed","turn","direct"):
                original=TEACHER/"target"/(c["id"]+"_"+mode+".npz")
                with np.load(original) as z:
                    steps=int(z["steps"]);schedule=np.zeros(steps,bool);schedule[z["starts"]]=True
                    for arm in (("sham","live") if mode=="fixed" else ("sham","live","borrowed")):
                        path=ROOT/"target"/(c["id"]+"_"+mode+"_"+arm+".npz")
                        if path.exists():continue
                        if arm=="sham":
                            env.sign=0;r=replay(env,c,z["a"])
                            r.update(initial_exact=np.array_equal(r["initial"],z["initial"]),
                                     observations_exact=np.array_equal(r["signatures"],z["signatures"]),
                                     state_exact=np.array_equal(r["q"],z["q"]),goal_exact=int(r["success"])==int(z["success"]))
                        else:
                            env.sign=1 if c["init"]==18 else -1
                            r=run_case(env,motor,models,c,mode,thresholds,None,clean_schedule=schedule if arm=="borrowed" else None)
                            r.update(env.metrics())
                        write_array(path,**r,original_sha=sha(original),arm=arm)
                        print(path.name,flush=True)
    finally:env.close()


if __name__=="__main__":
    (ROOT/"target").mkdir(exist_ok=True)
    if sys.argv[1]=="smoke":smoke()
    else:native()

