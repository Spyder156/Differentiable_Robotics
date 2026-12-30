"""Replay frozen donor schedules and their gap permutations on three fixed recipient motors."""
import hashlib
import io
import json

import numpy as np
import torch

from bank import LANG
from curvature import CurvaturePolicy
from demo_metrics import local_cost, score_schedule, stable
from demo_remote import packet, send
from model import PixelPolicy
from pixels import DESIGN, read
from quota_remote import representation

CLOCKS = ("magnitude", "magnitude_stop")
MOTORS = (*CLOCKS, "fixed")
METRICS = ("arm", "jaw", "combined")


def permutations(starts, uid):
    intervals = np.diff(starts)
    result = []
    for draw in range(64):
        generator = np.random.default_rng(stable(f"fair-motion-gap-placebo/{uid}/{draw}"))
        moved = np.r_[0, np.cumsum(generator.permutation(intervals))].astype(int)
        assert moved[-1] == starts[-1]
        result.append(moved)
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    config = json.loads(packet())
    models = {}
    for name in MOTORS:
        raw = packet()
        assert hashlib.sha256(raw).hexdigest() == config["weights"][name]
        loader = PixelPolicy if name == "fixed" else CurvaturePolicy
        models[name] = loader.load(io.BytesIO(raw)).model
    spec = json.loads(DESIGN.read_text())["splits"]
    sources = {r["id"]:r for split in ("unseen","validation") for r in spec[split]}
    with np.load(LANG) as lang:
        text = torch.from_numpy(((lang["tokens"] * lang["mask"][...,None]).sum(1) /
                                 lang["mask"].sum(1)[:,None]).astype("f")).cuda()
    rows = []
    for case in config["cases"]:
        uid = case["episode"]
        row = sources[uid]
        data, q, expert = read(row)
        assert len(q) == case["ticks"] and row["task"] == case["task"]
        measured = torch.from_numpy(q).cuda()
        prior = torch.from_numpy(np.concatenate((expert[:1]*0, expert[:-1]))).cuda()
        observed = {}
        controls = {}
        for recipient, model in models.items():
            state = representation(model, data, measured, prior, text[case["task"]])
            action = model.native(model.forecasts(state)).cpu().numpy()
            err = local_cost(expert, action)
            controls[recipient] = score_schedule(*err, expert, np.arange(0,len(q),10))
            for clock in CLOCKS:
                ref = config["clocks"][clock][str(uid)]
                starts = np.asarray(ref["starts"])
                baseline = score_schedule(*err, expert, starts)
                alternatives = [score_schedule(*err,expert,intervals) for intervals in permutations(starts,uid)]
                assert all(record["calls"]==baseline["calls"] for record in alternatives)
                distribution = {metric:[record[metric] for record in alternatives] for metric in METRICS}
                if recipient == clock:
                    for metric in METRICS:
                        assert abs(baseline[metric]-ref["own"][metric]) < 1e-6
                        assert abs(np.mean(distribution[metric][:8])-ref["same_gaps"][metric]) < 1e-6
                observed[clock+"/"+recipient] = dict(own=baseline, permutations=distribution)
        rows.append(dict(**case, crossed=observed, at10=controls))
    send("result.json",dict(seed=config["seed"], weights=config["weights"], rows=rows))


if __name__ == "__main__":
    main()
