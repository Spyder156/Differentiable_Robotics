"""Replay the sealed nominal releases and independently query the simulator's named predicates."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from sim_client import Sim


def main(root,lane,lanes):
    files=sorted(p for p in (root/"trials").glob("*.npz") if "_nominal_" in p.name)
    output=root/f"goal_replay_{lane}.jsonl"
    seen={json.loads(row)["file"] for row in output.read_text().splitlines()} if output.exists() else set()
    env=Sim(29310+lane,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(root/"sim_server.py"),log=str(root/f"goal_replay_{lane}.log"))
    try:
        with output.open("a",buffering=1) as dst:
            for path in files[lane::lanes]:
                if path.name in seen:continue
                with np.load(path) as z:
                    c=json.loads(str(z["case"]))
                    obs=env.fresh_reset(c["suite"],c["task"],c["init"])
                    def sha(data):return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()
                    initial=[env.fingerprint(),*(sha(obs[k]) for k in ("img","wrist","state"))]
                    actions=z["action"]
                    env._send(dict(cmd="replay_goals",actions=actions.astype(np.float64).tolist()))
                    rec=env._recv()
                    truth=np.asarray(rec["flags"],bool)
                    direct=bool(z["success"])
                    assert bool(rec["done"])==bool(truth[-1].all()),path
                    data=dict(file=path.name,case=c,steps=len(actions),draw=int(z["draw"]),interval=int(z["interval"]),
                              original=direct,replayed=bool(rec["done"]),goal_match=(direct==bool(rec["done"])),
                              same_initial=(initial==z["initial"].tolist()),same_length=(len(truth)==len(actions)+1),
                              exact_proprio_prefix=(rec["q_digest"]==sha(z["q"][:-1])),
                              predicates=rec["goals"],at_start=truth[0].tolist(),at_end=truth[-1].tolist(),
                              maximum_at_once=int(truth.sum(-1).max()),changed_ticks=np.flatnonzero(np.any(truth[1:]!=truth[:-1],axis=1)).tolist())
                    dst.write(json.dumps(data)+"\n")
    finally:env.close()


if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))

