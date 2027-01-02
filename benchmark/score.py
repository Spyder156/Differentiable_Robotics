"""Summarize paired LIBERO rollouts from archived training checkpoints."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


ARMS = ("native", "native_return", "geometry_return")


def held_cases(registry):
    seal = json.loads((registry / "registration.json").read_text())
    raw = (registry / "held.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != seal["files"]["held.json"]:
        raise ValueError("Held starts differ from the registration")
    return {case["id"]: case for case in json.loads(raw)["cases"]}


def read_runs(paths, cases):
    runs = defaultdict(dict)
    starts = {}
    checkpoints = {}
    for path in paths:
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                key = (r["family"], r["arm"], int(r["seed"]), int(r["step"]))
                case = r["case_id"]
                if key[1] not in ARMS or case not in cases or r["success"] not in ("0", "1"):
                    raise ValueError(f"Invalid rollout in {path}: {key}, {case}")
                if case in runs[key]:
                    raise ValueError(f"Duplicate rollout for {key}, {case}")
                for field in ("initial_sha256", "checkpoint_sha256", "raw_sha256"):
                    value = r[field]
                    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                        raise ValueError(f"Invalid {field} for {key}, {case}")
                start_key = (r["family"], case)
                if starts.setdefault(start_key, r["initial_sha256"]) != r["initial_sha256"]:
                    raise ValueError(f"Physical reset differs across policies for {start_key}")
                if checkpoints.setdefault(key, r["checkpoint_sha256"]) != r["checkpoint_sha256"]:
                    raise ValueError(f"Multiple sets of weights in cohort {key}")
                runs[key][case] = int(r["success"])
    return runs


def summarize(runs, cases):
    output = []
    for (family, arm, seed, step), observations in sorted(runs.items()):
        complete = len(observations) == len(cases)
        by_suite = defaultdict(list)
        by_task = defaultdict(list)
        for cid, result in observations.items():
            by_suite[cases[cid]["suite"]].append(result)
            by_task[cases[cid]["suite"], cases[cid]["task"]].append(result)
        output.append(dict(family=family, arm=arm, seed=seed, step=step,
                           solves=sum(observations.values()), evaluated=len(observations),
                           registered=len(cases), complete=complete,
                           success_rate=mean(observations.values()) if complete else None,
                           tasks_solved_on_either_start=sum(any(v) for v in by_task.values()) if complete else None,
                           tasks_solved_on_both_starts=sum(all(v) for v in by_task.values()) if complete else None,
                           suites={s: dict(solves=sum(v), evaluated=len(v)) for s, v in by_suite.items()}))
    return output


def resources(paths):
    groups = defaultdict(list)
    for path in paths:
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                groups[r["family"], r["arm"], int(r["seed"]), int(r["step"])].append(r)
    out = {}
    for key, values in groups.items():
        measures = {}
        for field in ("control_steps", "plans"):
            if all(r.get(field) not in (None,"") for r in values):
                counts = [int(r[field]) for r in values]
                if min(counts) <= 0:
                    raise ValueError(f"Invalid {field} for {key}")
                measures[field] = sum(counts)
        if "plans" in measures and "control_steps" in measures:
            measures["plans_per_100_controls"] = 100 * measures["plans"] / measures["control_steps"]
        hours = {float(r["gpu_hours"]) for r in values if r.get("gpu_hours")}
        if len(hours) > 1 or (hours and min(hours) < 0):
            raise ValueError(f"Inconsistent training GPU hours for {key}")
        if hours:
            measures["training_gpu_hours"] = hours.pop()
        out[key] = measures
    return out


def paired(runs, cases):
    out = []
    for (family, arm, seed, step), newer in sorted(runs.items()):
        if arm == "native" or newer.keys() != cases.keys():
            continue
        for other in ARMS[:ARMS.index(arm)]:
            old = runs.get((family, other, seed, step), {})
            if old.keys() != cases.keys():
                continue
            gains = losses = 0
            tasks = defaultdict(list)
            for cid, c in cases.items():
                delta = newer[cid] - old[cid]
                gains += delta == 1
                losses += delta == -1
                tasks[(c["suite"], c["task"])].append(delta)
            # Keep the two physical starts for each task together during resampling.
            diffs = [mean(rows) for rows in tasks.values()]
            rng = random.Random(7071)
            boot = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
            out.append(dict(family=family, arm=arm, reference=other, step=step, seed=seed,
                            new_solves=gains, lost_solves=losses, difference_pp=100*mean(diffs),
                            paired_discordances=gains+losses,
                            between_task_variation=len(set(diffs))>1,
                            task_bootstrap_interval_pp=[100*boot[49], 100*boot[1949]]))
    return out


def plot(rows, target, axis="step"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    families = sorted({r["family"] for r in rows})
    if not families:
        return
    fig, axes = plt.subplots(1, len(families), squeeze=False, figsize=(5*len(families), 4),
                             sharey=True, layout="constrained")
    colors = dict(zip(ARMS, ("#4e5969", "#b77919", "#107571")))
    for ax, family in zip(axes.flat, families):
        for arm in ARMS:
            seeds = sorted({r["seed"] for r in rows if r["family"] == family and r["arm"] == arm})
            for seed in seeds:
                pts = sorted((r[axis], 100*r["success_rate"]) for r in rows
                             if (r["family"], r["arm"], r["seed"]) == (family, arm, seed)
                             and r["complete"] and axis in r)
                if pts:
                    ax.plot(*zip(*pts), marker="o", color=colors[arm], label=f"{arm} · seed {seed}")
        name={"step":"Imitation updates","training_gpu_hours":"Training GPU hours",
              "imitation_gpu_hours":"Demonstration training GPU hours"}
        ax.set(title=family, xlabel=name[axis],
               ylim=(-3, 103))
        ax.grid(axis="y", alpha=.25)
        if ax.lines:
            ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("Completed LIBERO rollouts (%)")
    fig.savefig(target, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("registry", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("receipts", type=Path, nargs="+")
    args = p.parse_args()
    cases = held_cases(args.registry)
    runs = read_runs(args.receipts, cases)
    rows = summarize(runs, cases)
    costs = resources(args.receipts)
    for r in rows:
        r.update(costs[r["family"], r["arm"], r["seed"], r["step"]])
    args.output.mkdir(parents=True, exist_ok=True)
    data = dict(checkpoints=rows, comparisons=paired(runs, cases))
    (args.output / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot(rows, args.output / "success.png")
    if any(r["complete"] and "training_gpu_hours" in r for r in rows):
        plot(rows, args.output / "success_by_gpu_hour.png", axis="training_gpu_hours")


if __name__ == "__main__":
    main()
