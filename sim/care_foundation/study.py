"""Lock the pacing readout on source and calibration before held-layout trials."""
import json
from pathlib import Path

import numpy as np

from rollout import PROTOCOL, ROOT, run_case, uniform
from common import Motor
from observer import Observer
from sim_client import Sim
import torch


def files(split, arm):
    paths = sorted((ROOT / "outputs" / split / arm).glob("*.npz"))
    n = len(PROTOCOL["splits"][split]) * len(PROTOCOL["tasks"]) * len(PROTOCOL["suites"])
    if len(paths) != n:
        raise RuntimeError(f"{split}/{arm}: expected {n} complete trials, found {len(paths)}")
    return paths


def fit(motor_context=False):
    examples = {"shadow": [], "fork": []}
    for src in files("source", "fixed"):
        with np.load(src) as a, np.load(src.parent.parent / "fork" / src.name) as b:
            if not len(a["ticks"]):
                continue
            examples["shadow"].extend(zip(a["x"], a["advantage"]))
            k = int(np.flatnonzero(a["ticks"] == b["fork_tick"])[0])
            terminal = float(b["success"]) - float(a["success"])
            # Duration is secondary to a native terminal difference, bounded by 0.2.
            utility = terminal + 0.2*np.clip((float(a["steps"])-float(b["steps"]))/100, -1, 1)
            examples["fork"].append((a["x"][k], utility))
    all_x = np.asarray([x for x, _ in examples["shadow"]], dtype="d")
    specs = []
    for mode, rows in examples.items():
        x, y = map(np.asarray, zip(*rows))
        x = x.astype("d")
        mean, scale = x.mean(0), x.std(0).clip(.05)
        z = (x-mean)/scale
        if motor_context:
            z[:, :97] = 0
            mode = "context_" + mode
        bias = y.mean()
        weight = np.linalg.solve(z.T@z + len(x)*0.3*np.eye(z.shape[1]), z.T@(y-bias))
        model = dict(weight=weight, bias=bias, mean=mean, scale=scale)
        np.savez(ROOT / (mode+".npz"), **model)
        scores = ((all_x-mean)/scale)@weight + bias
        for rate in (.1,.25):
            specs.append(dict(arm=f"{mode}_{int(100*rate)}", model=mode, threshold=float(np.quantile(scores,1-rate)), rate=rate))
    (ROOT/("context_candidates.json" if motor_context else "candidates.json")).write_text(json.dumps(specs, indent=2))
    return specs


def totals(split, arm):
    totals = dict(wins=0, steps=0, calls=0, changes=0, candidates=0)
    for p in files(split, arm):
        with np.load(p) as d:
            totals["wins"] += int(d["success"])
            totals["steps"] += int(d["steps"])
            totals["calls"] += int(d["calls"])
            totals["changes"] += int(d["changed"].sum())
            totals["candidates"] += len(d["ticks"])
    return totals


def deploy(env, motor, observer, split, arm, spec=None):
    model = None
    threshold = 0
    rate = 0
    if spec:
        rate = spec["rate"]
        if arm != "random":
            with np.load(ROOT / (spec["model"] + ".npz")) as weights:
                model = dict(weights)
            threshold = spec["threshold"]
    for layout in PROTOCOL["splits"][split]:
        for task in PROTOCOL["tasks"]:
            for suite in PROTOCOL["suites"]:
                run_case(env, motor, observer, (suite,task,layout), arm,split,model,threshold,rate)


def main():
    torch.set_num_threads(1)
    ck = torch.load(ROOT/"turn.pt", map_location="cpu", weights_only=False)
    observer = Observer(ck["vision_dim"], ck["text_dim"], "turn")
    observer.load_state_dict(ck["state"])
    observer.eval()
    env = Sim(28719, venv="/opt/aktok_recovery_sim/venv/bin/python", server=str(ROOT/"sim_server.py"), log=str(ROOT/"env.log"))
    try:
        motor = Motor()
        deploy(env,motor,observer,"source","fixed")
        deploy(env,motor,observer,"source","fork")
        candidates = fit()
        deploy(env,motor,observer,"calibration","fixed")
        ranking = []
        for c in candidates:
            deploy(env,motor,observer,"calibration",c["arm"],c)
            scores = totals("calibration",c["arm"])
            ranking.append(((-scores["wins"], scores["steps"], scores["changes"], c["arm"]), c, scores))
        ranking.sort(key=lambda r:r[0])
        _, selected, result = ranking[0]
        selected = dict(selected, rate=result["changes"]/max(1,result["candidates"]))
        (ROOT/"selection.json").write_text(json.dumps(dict(selected=selected, scores=ranking, fixed=totals("calibration","fixed")),indent=2))
        for arm in ("fixed","learned","random"):
            deploy(env,motor,observer,"test",arm,selected if arm != "fixed" else None)
        (ROOT/"complete.json").write_text(json.dumps({a:totals("test",a) for a in ("fixed","learned","random")},indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
