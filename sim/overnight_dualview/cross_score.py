"""Pair real wrist interventions across both camera objectives on the complete fixed-cadence deployment."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from motor_design import ARMS, SEEDS, VIEWS, sha, write


def read(path):
    return json.loads(path.read_text())


def index(row):
    return row["suite"], row["task"], row["init"], row["seed"]


def estimate(by_case):
    """Resample complete task clusters, retaining both initializations and all motor fits."""
    by_task = defaultdict(list)
    for case, delta in sorted(by_case.items()):
        by_task[case[:2]].append(delta)
    if not by_task:
        return None
    counts = np.array([len(values) for values in by_task.values()])
    sums = np.array([sum(values) for values in by_task.values()])
    draws = np.random.default_rng(812).integers(0, len(counts), (10000, len(counts)))
    sample = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(episodes=int(counts.sum()), tasks=len(counts), effect=float(sums.sum() / counts.sum()),
                task_interval=np.quantile(sample, [.025, .975]).tolist())


def score(root):
    results = root / "dualview"
    records = {}
    fits = defaultdict(list)
    protocols = set()
    rejected = set()
    sources = {}
    for arm in ARMS:
        folder = results / arm
        if not (folder / "verified.json").is_file():
            return False
        verified = read(folder / "verified.json")
        protocols.add(verified["protocol"])
        assert verified["physical_rollouts"] == 480 and verified["paired_cases"] == 240
        base = folder / "outputs" / arm
        assert sha(base / "scores.json") == verified["native_scores"]
        sources[arm] = read(folder / "source" / arm / "exterior_source_parity.json")
        for bad in read(base / "scores.json")["prefix_exceptions"]:
            rejected.add(index(bad))
        for view in VIEWS:
            for seed in SEEDS:
                fit = read(base / "models" / f"{view}_{seed}.json")
                fits[seed].append(fit)
        for row in read(base / "rows.json"):
            key = index(row)
            cell = records.setdefault(key, {})
            assert (arm, row["kind"]) not in cell
            cell[arm, row["kind"]] = row
    assert len(protocols) == 1 and len(records) == 240
    for seed in SEEDS:
        assert len(fits[seed]) == 4
        for field in ("initial_parameters", "schedule", "split_targets", "steps", "parameters", "protocol"):
            assert all(f[field] == fits[seed][0][field] for f in fits[seed]), (seed, field)
    exact = set()
    for k, cell in records.items():
        assert len(cell) == 4
        assert len({(v["instruction"], v["exposure"], v["has_subject"]) for v in cell.values()}) == 1
        if len({tuple(v["start"]) for v in cell.values()}) == 1 and k not in rejected:
            exact.add(k)
    groups = {}
    for exposure in ("familiar", "unseen", "all"):
        subset = {k:c for k,c in records.items()
                  if exposure == "all" or c["ordered","repeat"]["exposure"] == exposure}
        for population in ("all_starts", "exact_starts"):
            cases = {k:v for k,v in subset.items() if population == "all_starts" or k in exact}
            for metric in ("success", "lift"):
                sample = {k:v for k,v in cases.items() if metric == "success" or v["ordered","repeat"]["has_subject"]}
                values = {(a,v):{k:int(c[a,v][metric]) for k,c in sample.items()} for a in ARMS for v in VIEWS}
                gains = {a:{k:values[a,"dual"][k] - values[a,"repeat"][k] for k in sample} for a in ARMS}
                interactions = {k:gains["ordered"][k] - gains["static"][k] for k in sample}
                groups[f"{exposure}/{population}/{metric}"] = dict(
                    paired=len(sample), counts={f"{a}/{v}":sum(vals.values()) for (a,v),vals in values.items()},
                    wrist_effect={a:estimate(changes) for a,changes in gains.items()},
                    interaction=estimate(interactions))
    write(results/"comparison.json",dict(protocol=protocols.pop(), total_native_rollouts=960,
          pairs_per_encoder=240, exact_across_four=len(exact),
          excluded_from_strict=[list(k) for k in sorted(set(records)-exact)], calibration=sources, groups=groups,
          interpretation="Real wrist minus duplicate exterior within each camera. Interaction is the temporal camera wrist effect minus the spatial and semantic camera wrist effect. Each camera objective has one pretrained instance and its own physical worker. Task intervals condition on the three motor fits."))
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    assert score(p.parse_args().root)

