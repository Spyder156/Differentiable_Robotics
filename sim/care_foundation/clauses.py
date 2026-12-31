"""Inspect official multipart task requirements after each discordant policy has finished."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sim_client import Sim

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument("split");args=p.parse_args()
    split=args.split;out=ROOT/"outputs"/split
    env=Sim(28734,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"clause_env.log"))
    try:
        results=[]
        for path in sorted((out/"fixed").glob("*.npz")):
            other=out/"learned"/path.name
            with np.load(path) as a,np.load(other) as b:
                if bool(a["success"])==bool(b["success"]):continue
                suite,task,layout=path.stem.split("_")
                record=dict(case=path.stem,instruction=str(a["instruction"]),arms={})
                for arm,data in (("fixed",a),("learned",b)):
                    env.fresh_reset(suite,int(task[1:]),int(layout[1:]))
                    assert env.fingerprint()==str(data["initial"][0])
                    native=env.replay_goals(data["actions"])
                    flags=np.asarray(native["flags"],dtype=bool)
                    assert len(flags)==int(data["steps"])+1
                    assert bool(native["done"])==bool(data["success"])
                    record["clauses"]=native["goals"]
                    record["arms"][arm]=dict(terminal=flags[-1].tolist(),ever=flags.any(0).tolist(),
                        first_ticks=[int(np.flatnonzero(f)[0]) if f.any() else None for f in flags.T],
                        last_ticks=[int(np.flatnonzero(f)[-1]) if f.any() else None for f in flags.T],
                        steps=len(flags)-1,q_sha=native["q_digest"],terminal_sha=native["terminal_digest"])
                    certified=ROOT/"replays"/"pace"/split/path.stem/(arm+".npz")
                    if certified.exists():
                        with np.load(certified) as c:
                            digest=hashlib.sha256(np.ascontiguousarray(c["q"][:-1]).tobytes()).hexdigest()
                            assert digest==native["q_digest"]
                results.append(record)
        (ROOT/(split+"_clauses.json")).write_text(json.dumps(results,indent=2))
    finally:env.close()


if __name__=="__main__":main()
