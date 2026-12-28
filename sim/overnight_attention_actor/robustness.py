"""Simultaneous native whole-task intervals with shared tasks and training seeds preserved."""
import argparse
import json
from pathlib import Path

import numpy as np


MAIN = [
    ("causal","bidi"),("gru","causal"),("gru","bidi"),("bidi","goal_memory"),
    ("goal_memory","correspond"),("correspond","binding"),
    ("binding","binding_state"),("binding_state","binding_action")
]
CAMERAS = [("raw","v1c"),("raw","ema"),("ema","v1c")]


def intervals(values, sim):
    delta = values.mean(axis=(0,1))
    radius = np.quantile(np.abs(sim-delta).max(axis=1),.95)
    return np.clip(np.stack((delta-radius,delta+radius),axis=1),-1,1).tolist()


def family(rows, comparisons, seeds):
    familiar = [r for r in rows if r["exposure"] == "familiar" and r["seed"] in seeds]
    tasks = sorted({(r["suite"],r["task"]) for r in familiar})
    assert len(tasks) == 30
    y = {(r["kind"],r["seed"],r["suite"],r["task"],r["init"]):int(r["success"]) for r in familiar}
    starts = sorted({r["init"] for r in familiar})
    assert len(starts) == 2
    delta = np.empty((len(tasks),len(seeds),len(comparisons)))
    for t,(suite,task) in enumerate(tasks):
        for j,seed in enumerate(seeds):
            for k,(reference,treated) in enumerate(comparisons):
                delta[t,j,k] = np.mean([y[treated,seed,suite,task,init] - y[reference,seed,suite,task,init] for init in starts])
    rng = np.random.default_rng(25611)
    task_draws = rng.integers(len(tasks),size=(10000,len(tasks)))
    seed_draws = rng.integers(len(seeds),size=(10000,len(seeds)))
    over_tasks = delta[task_draws].mean(axis=1)
    conditional = over_tasks.mean(axis=1)
    crossed = np.take_along_axis(over_tasks,seed_draws[:,:,None],axis=1).mean(axis=1)
    a = intervals(delta,conditional)
    b = intervals(delta,crossed)
    result = []
    for i,(left,right) in enumerate(comparisons):
        result.append(dict(reference=left,treatment=right,difference=float(delta[:,:,i].mean()),
                           fit_differences=dict(zip(seeds,delta[:,:,i].mean(axis=0).tolist())),
                           joint_task_interval=a[i],joint_task_and_seed_interval=b[i],
                           pointwise_crossed_interval=np.quantile(crossed[:,i],[.025,.975]).tolist()))
    return dict(tasks=len(tasks),starts_per_task=len(starts),seeds=seeds,conditions=comparisons,comparisons=result,
                primary_endpoint="Native whole-task success on the 30 familiar LIBERO instructions.",
                scope="All differences are treated minus reference. Intervals share task draws across the whole family and use the 95th percentile of the maximum absolute centered bootstrap difference. The crossed sensitivity independently resamples the three observed fit seeds in addition to whole tasks. With three seeds it is a finite-sample sensitivity, not a precise estimate for arbitrary future trainings. Native starts remain paired within task and fit.")


def run(root):
    main=json.loads((root/"rows.json").read_text());regional=json.loads((root/"contrast/rows.json").read_text())
    data=dict(temporal_mixers=family(main,MAIN,[11,22,33]),regional_cameras=family(regional,CAMERAS,[11,22,33]))
    path=root/"simultaneous_intervals.json";path.write_text(json.dumps(data,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    run(p.parse_args().root)
