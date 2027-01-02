"""Replay one separately enrolled source tape and certify the optional prefix handoff."""
import json
from pathlib import Path

import numpy as np
from native_env import ROOT, digest, start, terminal, write
from rollin import replay


if __name__=="__main__":
    folder=ROOT/"extension/rollins"
    rows=json.loads((folder/"manifest.json").read_text())["eligible"]
    selected=next(row for row in rows if row["suite"]=="spatial" and row["task"]==0)
    path=folder/(selected['case_id']+'.npz')
    env=start(33212)
    report=dict(case=selected,requested_remaining=15)
    try:
        with np.load(path,allow_pickle=False) as data:
            try:
                obs,cut=replay(env,folder,selected,remaining=15)
                report["exact_archived_handoff"]=True
            except (AssertionError,ValueError) as err:
                report["exact_archived_handoff"]=False
                report["discrepancy"]=str(err)
                obs=env.fresh_reset(selected['suite'], selected['task'], selected['layout'])
                initial=[env.fingerprint(),*(digest(obs[k]) for k in ("img","wrist","state"))]
                report["initial_exact"]=[a==b for a,b in zip(initial,data['initial'])]
                cut=int(data['cuts'][1])
                for a in data['actions'][:cut]:
                    obs=env.step(a)
                    assert not obs["done"]
                report["handoff_q_exact"]=bool(np.array_equal(obs["state"],data["q"][1]))
                report["handoff_camera_exact"]=[digest(obs[k])==str(data[n][1]) for k,n in (('img','front'),('wrist','wrist'))]
            for count,action in enumerate(data["actions"][cut:],1):
                obs=env.step(action)
                if obs["done"]:break
            result=terminal(env,obs)
            report.update(goal=result['goal'],actual_suffix_controls=count,cut=cut,flags=result["flags"])
        write(ROOT/"extension/rollin_check.json",report)
    finally:
        env.close()
