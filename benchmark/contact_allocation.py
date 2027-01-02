"""Measure where equal chunk weights would fall on earlier recorded executions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def measure(path, root):
    digest = json.loads((root / "digests" / path.parent.name / path.with_suffix(".json").name).read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest["sha256"]:
        raise ValueError(f"Unverified execution {path}")
    with np.load(path, allow_pickle=False) as data:
        n = int(data["steps"])
        goal = bool(data["goal"])
        blocks = n // 20
        target = data["targets"]
        record = dict(case=path.stem, task=f"{data['suite']}/{int(data['task'])}",
                      seed=int(data["seed"]), success=goal, has_target=bool(len(target)))
        if not len(target) or not blocks:
            return record
        # Post-action physical state. Require the same named target to be held for three states.
        g = data["grasp"][:, target]
        event_ticks = np.flatnonzero((~g[:-3] & g[1:-2] & g[2:-1] & g[3:]).any(axis=1))
        if not len(event_ticks) or event_ticks[0] >= 20*blocks:
            return record
        tick = int(event_ticks[0])
        launches = data["launch"]
        launches = launches[launches < 20*blocks].reshape((blocks, 2))
        if not np.array_equal(launches[:, 0], np.arange(blocks)*20):
            raise ValueError("Unexpected historical rollout cadence")
        cuts = launches[:, 1] % 20
        if not np.all((cuts >= 5) & (cuts <= 15)):
            raise ValueError("Unexpected within-block cut")
        # Two equal-mass chunks per 20 controls. Uniform per-control mass is one unit.
        # As a control, assign cuts from the other blocks to this exact event phase.
        lengths = np.where(tick % 20 < cuts, cuts, 20-cuts)
        weights = 10.0 / lengths
        block = tick // 20
        others = np.delete(weights, block)
        record.update(tick=tick, length=int(lengths[block]), factor=float(weights[block]),
                      shuffled=float(others.mean()) if len(others) else None)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    all_rows = []
    for seed in (11, 22, 33):
        tag = f"intention_{seed}_5400_geometry"
        files = sorted((args.archive / "trials" / tag).glob("*.npz"))
        if len(files) != 80:
            raise ValueError(f"Expected 80 archived starts for {tag}, saw {len(files)}")
        all_rows.extend(measure(f, args.archive) for f in files)
    events = [r for r in all_rows if r.get("shuffled") is not None]
    per_task = {}
    for r in events:
        per_task.setdefault(r["task"], []).append(r["factor"]-r["shuffled"])
    effects = np.array([np.mean(v) for v in per_task.values()])
    rng = np.random.default_rng(211)
    boot = rng.choice(effects, size=(5000, len(effects))).mean(1)
    summary = dict(executions=len(all_rows), target_eligible=sum(r["has_target"] for r in all_rows),
                   events=len(events), represented_instructions=len(effects),
                   mean_actual=float(np.mean([r["factor"] for r in events])),
                   mean_shuffled=float(np.mean([r["shuffled"] for r in events])),
                   task_mean_difference=float(effects.mean()), task_interval=np.quantile(boot, [.025,.975]).tolist(),
                   per_seed={s: dict(events=len(v), mean_factor=float(np.mean([r["factor"] for r in v])))
                             for s in (11,22,33) if (v := [r for r in events if r["seed"]==s])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, rows=all_rows), indent=2)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
