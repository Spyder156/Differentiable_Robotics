"""Check whether the student's actions can affect the whole-task return after a teacher prefix."""
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark.rollin import SUFFIX_LENGTHS, replay
from benchmark.registry import HORIZONS


def choose(rows):
    # Two physically eligible instructions per suite, independent of the student or its results.
    out = []
    for suite in ("spatial", "object", "goal", "10"):
        candidates = [r for r in rows if r["suite"]==suite]
        key = lambda r:hashlib.sha256(("rollin-check/"+r["case_id"]).encode()).digest()
        out.extend(sorted(candidates,key=key)[:2])
    return out


def check(sim, folder, destination):
    folder = Path(folder)
    destination = Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    bank = json.loads((folder/"manifest.json").read_text())
    records = []
    for row in choose(bank["eligible"]):
        with np.load(folder/(row["case_id"]+".npz"),allow_pickle=False) as tape:
            commands = tape["actions"]
        for remaining in SUFFIX_LENGTHS:
            record = dict(case_id=row["case_id"], suite=row["suite"], remaining=remaining,
                          tape_sha256=row["tape_sha256"])
            for mode in ("teacher","hold"):
                obs, cut = replay(sim,folder,row,remaining)
                if mode=="teacher":
                    actions=commands[cut:]
                else:
                    action=np.zeros(7,dtype=np.float32)
                    action[-1]=commands[cut-1,-1]
                    actions=[action]*min(remaining+20,HORIZONS[row["suite"]]-cut)
                for steps, action in enumerate(actions,1):
                    obs=sim.step(action)
                    if obs.get("done",False):
                        break
                flags=sim.replay_goals([])["flags"][-1]
                solved=bool(all(flags))
                if not flags or solved!=bool(obs.get("done",False)):
                    raise ValueError("Official predicate and terminal flag disagree")
                if mode=="teacher" and (not solved or steps!=remaining):
                    raise ValueError(f"Source suffix failed to reproduce {row['case_id']}")
                record[mode]=dict(success=solved,controls=steps)
            records.append(record)
            output=destination/"rollin_control.json"
            tmp=output.with_suffix(".tmp")
            tmp.write_text(json.dumps(records,indent=2)+"\n")
            tmp.replace(output)
    return records
