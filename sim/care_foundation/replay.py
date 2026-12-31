"""Recover full-resolution native frames and certify them against a finished rollout."""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np

from sim_client import Sim

ROOT=Path(__file__).resolve().parent


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("arms",nargs="+")
    p.add_argument("--split",default="source")
    p.add_argument("--allocation",action="store_true")
    args=p.parse_args()
    m=re.fullmatch(r"(spatial|object|goal|10)_t(\d+)_i(\d+)",args.case)
    if not m:raise ValueError(args.case)
    suite,task,layout=m.groups()
    data_root=ROOT/("allocation" if args.allocation else "outputs")
    env=Sim(28732,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"replay_env.log"))
    try:
        for arm in args.arms:
            with np.load(data_root/args.split/arm/(args.case+".npz")) as original:
                target=ROOT/"replays"/("allocation" if args.allocation else "pace")/args.split/args.case/(arm+".npz")
                if target.exists():continue
                target.parent.mkdir(parents=True,exist_ok=True)
                obs=env.fresh_reset(suite,int(task),int(layout))
                instruction=obs["task"]
                assert [env.fingerprint(),*(digest(obs[k]) for k in ("img","wrist","state"))]==original["initial"].tolist()
                front=[];wrist=[];q=[];n=len(original["actions"])
                for tick in range(n+1):
                    if tick<n and tick%16==0:
                        assert np.array_equal(obs["img"][::2,::2],original["front"][tick//16])
                        assert np.array_equal(obs["wrist"][::2,::2],original["wrist"][tick//16])
                    front.append(obs["img"]);wrist.append(obs["wrist"]);q.append(obs["state"])
                    if tick<n:
                        assert not obs.get("done",False)
                        obs=env.step(original["actions"][tick])
                assert bool(obs["success"])==bool(original["success"])
                fields={k:original[k] for k in ("changed","windows","ticks","fork_tick") if k in original}
                tmp=target.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,front=front,wrist=wrist,q=q,actions=original["actions"],instruction=instruction,
                                        success=original["success"],initial=original["initial"],**fields)
                tmp.replace(target)
                print(target,n,flush=True)
    finally:env.close()


if __name__=="__main__":
    main()
