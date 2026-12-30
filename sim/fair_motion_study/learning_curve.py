"""Compare training stages on the same physical scenes in the miniature OpenPI experiment."""
import json
from pathlib import Path

import numpy as np


MODES = ("stock", "stock_matched", "mixed_fixed", "direct", "turn")
LABELS = ("Stock π0.5", "Stock + action loss", "History + fixed", "Direct gate", "Geometric gate")
STEPS = (600, 2400, 9600, 19200, 38400)


def common_starts(path, cases, steps, seeds):
    stages = {str(step): {} for step in steps}
    complete = []
    for seed in seeds:
        for case in cases:
            family = {}
            for step in steps:
                folder = path / "native" / f"step{step}_seed{seed}"
                for mode in MODES:
                    f = folder / f"{case['id']}_{mode}_live.npz"
                    if f.is_file():
                        family[step, mode] = f
            if len(family) != len(steps) * len(MODES):
                continue
            first = None
            for (step, mode), f in family.items():
                with np.load(f) as z:
                    signature = z["initial"].tolist()
                    if first is None:
                        first = signature
                    elif first[0] != signature[0]:
                        raise ValueError(f"Physical reset differed at {f}")
                    entry = stages[str(step)].setdefault(mode, dict(goals=0, calls=0, controls=0, identical_resets=0))
                    entry["goals"] += int(z["success"])
                    entry["calls"] += len(z["start"])
                    entry["controls"] += int(z["steps"])
                    entry["identical_resets"] += int(first == signature)
            complete.append([seed, case["id"]])
    return dict(n=len(complete), expected=len(cases)*len(seeds), starts=complete, rows=stages)


def write(root):
    cases = json.loads((root / "native_protocol.json").read_text())["final"]["cases"]
    balanced = [c for c in cases if c["task"] in (0, 4)]
    curves = {
        "balanced": common_starts(root, balanced, STEPS, (11,)),
        "full": common_starts(root, cases, (9600, 38400), (11, 22, 33)),
    }
    metrics = {}
    for mode in MODES:
        for step in STEPS:
            receipts = [root / "runs" / f"{mode}_{seed}" / f"step{step}.json" for seed in (11,22,33)]
            rows = [json.loads(p.read_text()) for p in receipts if p.is_file()]
            assert all(r["mode"] == mode for r in rows)
            if rows:
                metrics.setdefault(mode, {})[str(step)] = [
                    dict(seed=r["seed"], batch=r["batch"], steps=r["steps"], **r["source"]) for r in rows]
    data = dict(panels=curves, demonstrations=metrics)
    (root / "learning_curve.json").write_text(json.dumps(data, indent=2) + "\n")
    if not all(p["n"] for p in curves.values()):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors = ("#3f3f46", "#8a6251", "#146c83", "#ba642c", "#007f5f")
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.15), constrained_layout=True)
    ax, mid, large = axes
    for mode, label, color in zip(MODES, LABELS, colors):
        src = metrics[mode]
        xs = [s for s in STEPS if str(s) in src]
        ax.plot(range(len(xs)), [np.mean([r["arm_mae"] for r in src[str(s)]]) for s in xs],
                color=color, marker="o", ms=4, label=label)
        for p, target, steps in ((curves["balanced"], mid, STEPS), (curves["full"], large, (9600, 38400))):
            ys = [p["rows"][str(s)][mode]["goals"] / p["n"] for s in steps]
            target.plot(range(len(steps)), ys, color=color, marker="o", ms=4)
    ax.set_title("Expert observations")
    ax.set_ylabel("Mean absolute arm-command error")
    for target, p, heading in ((mid, curves["balanced"], "Five training checkpoints"),
                               (large, curves["full"], "Two training budgets")):
        target.set_title(heading)
        target.set_ylabel(f"Goals reached · {p['n']}/{p['expected']} matched starts")
        target.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        target.set_ylim(bottom=-0.01)
    for target, labels in ((ax, STEPS), (mid, STEPS), (large, (9600, 38400))):
        target.set_xticks(range(len(labels)), [f"{s/1000:g}k" for s in labels])
        target.set_xlabel("Optimizer updates")
        target.grid(axis="y", alpha=.2)
        target.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
    fig.savefig(root / "learning_curve.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    write(Path(sys.argv[1]))

