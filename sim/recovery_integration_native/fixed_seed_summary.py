"""Pair the independently trained fixed-cadence motors on identical native starts."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_trial(path):
    with np.load(path) as data:
        target = int(data["truth_target"])
        held = data["truth_grasp"][:, target] & (data["truth_rise"][:, target] > .025)
        return int(data["success"]), int(held.any()), str(data["initial"])


def summarize(root):
    roster = json.loads((root / "protocol.json").read_text())["rows"]
    cases = [case for case in roster if case["split"] == "test"]
    instructions = np.array([case["task_name"] for case in cases])
    tasks = sorted(set(instructions))
    seeds = (11, 22, 33)
    arms = ("ordinary", "corrected")
    outcomes = np.empty((len(seeds), len(arms), len(cases), 2), dtype=int)
    assert len(cases) == 90 and len(tasks) == 9
    starts = {}
    for i, seed in enumerate(seeds):
        for j, arm in enumerate(arms):
            folder = root / "test/live" / f"{arm}_{seed}_fixed"
            assert {p.stem for p in folder.glob("*.npz")} == {row["id"] for row in cases}
            for k, row in enumerate(cases):
                identifier = row["id"]
                goal, held, fingerprint = read_trial(folder / f"{identifier}.npz")
                assert starts.setdefault(identifier, fingerprint) == fingerprint
                outcomes[i, j, k] = (goal, held)
    delta = outcomes[:, 1] - outcomes[:, 0]
    by_seed = {}
    for i, seed in enumerate(seeds):
        counts = {arm: outcomes[i, j].sum(axis=0).tolist() for j, arm in enumerate(arms)}
        counts["gains"] = (delta[i] == 1).sum(axis=0).tolist()
        counts["losses"] = (delta[i] == -1).sum(axis=0).tolist()
        by_seed[seed] = counts
    # A task draw retains its paired layouts, perturbations and all three seeds.
    task_mean = np.array([delta[:, instructions == task].mean(axis=(0, 1)) for task in tasks])
    rng = np.random.default_rng(397)
    sampled = rng.integers(len(tasks), size=(10000, len(tasks)))
    ci = np.quantile(task_mean[sampled].mean(axis=1), (.025, .975), axis=0)
    return {
        "fields": ["native_terminal_goal", "target_held_above_25mm"],
        "starts": len(cases), "instructions": len(tasks), "seeds": seeds,
        "per_seed": by_seed,
        "total": {arm: outcomes[:, j].sum(axis=(0, 1)).tolist() for j, arm in enumerate(arms)},
        "denominator_per_arm": len(seeds) * len(cases),
        "corrected_minus_ordinary_pp": (100 * delta.mean(axis=(0, 1))).tolist(),
        "paired_task_bootstrap_95_pp": {"low": (100 * ci[0]).tolist(), "high": (100 * ci[1]).tolist()},
        "paired_delta_per_task": {task: val.tolist() for task, val in zip(tasks, task_mean)},
        "bootstrap": "10000 draws of nine whole tasks with replacement, all starts and model seeds paired",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    target = args.root / "fixed_seed_summary.json"
    tmp = target.with_suffix(".part")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(target)
    print(json.dumps(result["per_seed"]))
