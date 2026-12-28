"""Pair both new charts against the original unmodified static camera on identical motor starts."""
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


def read(p):return json.loads(p.read_text())


def compare(root):
    chart=root/"camera_chart";camera=root/"encoder_ablation"
    if not ((chart/"verified.json").exists() and (camera/"motor.complete").exists()):return False
    rows=read(chart/"rows.json");original=[r for r in read(camera/"motor_rows.json") if r["kind"]=="static"]
    assert len(original)==240
    key=lambda r:(r["suite"],r["task"],r["init"],r["seed"])
    ref={key(r):r for r in original};stats={}
    for arm in ("bounded","wide"):
        for seed in (11,22,33):
            fit=read(chart/arm/"models"/f"{arm}_{seed}.json");base=read(camera/"static/models"/f"static_{seed}.json")
            for k in ("initial_parameters","full_training_schedule","source_labels","steps","params"):
                assert fit[k]==base[k],(arm,seed,k)
        for group in ("familiar","unseen","all"):
            arr=[r for r in rows if r["kind"]==arm and (group=="all" or r["exposure"]==group)];other=[ref[key(r)] for r in arr]
            exact=[a["start"]==b["start"] for a,b in zip(arr,other)]
            d=np.array([int(a["success"])-int(b["success"]) for a,b in zip(arr,other)])
            bytask=defaultdict(list)
            for r,x in zip(arr,d):bytask[r["suite"],r["task"]].append(x)
            m=np.array([np.mean(bytask[k]) for k in sorted(bytask)])
            ci=np.quantile(np.random.default_rng(812).choice(m,(10000,len(m))).mean(1),[.025,.975])
            stats[arm+"/"+group]=dict(n=len(d),exact_initials=sum(exact),chart_solves=sum(r["success"] for r in arr),
                static_solves=sum(r["success"] for r in other),gains=int((d>0).sum()),losses=int((d<0).sum()),task_interval=ci.tolist(),
                strict_n=int(sum(exact)),strict_gains=int((d[np.array(exact)]>0).sum()),strict_losses=int((d[np.array(exact)]<0).sum()))
    p=chart/"static_comparison.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(stats,indent=2));tmp.replace(p)
    return True


if __name__=="__main__":assert compare(Path(sys.argv[1]))
