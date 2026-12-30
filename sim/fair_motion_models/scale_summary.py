"""Compare held demonstration actions at equal spatial resolution, batch, draws and updates."""
import hashlib
import json
import time

import numpy as np

from mirror import BASE, write

ROOT = BASE / "demonstrations" / "scale"
SEEDS = (11, 22, 33)
MODES = ("fixed", "direct", "turn")


def paired(reader, mode, split, seeds):
    entries = []
    for seed in seeds:
        arms = [reader[(family, mode, seed)] for family in ("intact", "bridge")]
        checks = [[(row["task"], row["episode"], row["split"]) for row in arm] for arm in arms]
        assert checks[0] == checks[1]
        for intact, bridge in zip(*arms):
            if intact["split"] != split:
                continue
            assert intact["own"]["ticks"] == bridge["own"]["ticks"]
            entries.append((intact["task"], intact["episode"], seed, intact, bridge))
    tasks = sorted({record[0] for record in entries})
    episodes = {(record[0], record[1]) for record in entries}
    per_task = {}
    for task in tasks:
        group = [record for record in entries if record[0] == task]
        measures = {}
        for condition in ("own", "fixed", "same_gaps"):
            weights = [a[3][condition]["ticks"] for a in group]
            for metric in ("arm", "jaw", "combined"):
                name = condition + "_" + metric
                measures[name] = [float(np.average([a[i][condition][metric] for a in group], weights=weights))
                                  for i in (3, 4)]
            measures[condition + "_calls_per_control"] = [sum(a[i][condition]["calls"] for a in group) / sum(weights)
                                                          for i in (3, 4)]
        per_task[str(task)] = measures
    rng = np.random.default_rng(5261)
    sample = rng.integers(len(tasks), size=(6000, len(tasks)))
    metrics = {}
    for name in next(iter(per_task.values())):
        values = np.array([measures[name] for measures in per_task.values()])
        difference = values[:, 0] - values[:, 1]
        metrics[name] = dict(intact=float(values[:, 0].mean()), bridge=float(values[:, 1].mean()),
                             intact_minus_bridge=float(difference.mean()),
                             task_interval=np.percentile(difference[sample].mean(1), [2.5, 97.5]).tolist())
    return dict(seeds=list(seeds), tasks=len(tasks), distinct_episodes=len(episodes),
                distinct_controls=sum(a[3]["own"]["ticks"] for a in entries if a[2] == seeds[0]),
                metrics=metrics, per_task=per_task)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    reader = {}
    digests = {}
    while True:
        for family in ("intact", "bridge"):
            for mode in MODES:
                for seed in SEEDS:
                    key = (family, mode, seed)
                    path = ROOT / f"{family}_{mode}_{seed}_2400.json"
                    if key in reader or not path.is_file():
                        continue
                    raw = path.read_bytes()
                    record = json.loads(raw)
                    lock = json.loads((BASE / family / "models" / f"family_{seed}_2400.json").read_text())
                    assert lock["models"][mode] == record["checkpoint"]
                    reader[key] = record["rows"]
                    digests[path.name] = hashlib.sha256(raw).hexdigest()
        summaries = {}
        for mode in MODES:
            common = [seed for seed in SEEDS if all((fam, mode, seed) in reader for fam in ("intact", "bridge"))]
            if common:
                for split in ("validation", "unseen"):
                    summaries[mode + "_" + split] = paired(reader, mode, split, common)
        if summaries:
            write(ROOT / "paired_summary.json", json.dumps(dict(
                estimand="Equal task weights. Within-task expert replay errors are weighted by recorded controls and averaged across available common seeds.", 
                inference="Conditional instruction bootstrap over named tasks. All arms see the same genuine past observations and applied commands.",
                completed=len(reader), expected=18, inputs=digests, comparisons=summaries), indent=2, allow_nan=False).encode())
        if len(reader) == 18:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
