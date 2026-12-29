"""Export paired terminal outcomes without images or model weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def miniature(folder, methods):
    sets = [{p.name for p in (folder / method).glob("*_i12.npz")} for method in methods]
    rows = {}
    for filename in sorted(set.intersection(*sets)):
        choices = {}
        for method in methods:
            with np.load(folder / method / filename) as recorded:
                key = "success" if "success" in recorded else "goal"
                choices[method] = int(recorded[key])
        rows[Path(filename).stem] = choices
    return rows


def export(root, output):
    native = root.parent / "matched_dual_native"
    trials = native / "trials"
    flow = read(root / "pretrained/native_scores.json")
    release = read(root / "pretrained/producer_hashes.json")
    flow_outcomes = {}
    for row in flow["rows"]:
        case = flow_outcomes.setdefault(row["case"], {"instruction": row["instruction"]})
        case[row["mode"]] = row["success"]
    summary = {
        "measure": "Native LIBERO terminal success, one selected initial state (12) per task.",
        "miniature_1800": miniature(trials, ["fixed_11", "direct_11", "turn_11"]),
        "miniature_18000": miniature(trials, ["mature_fixed_11", "mature_direct_11", "mature_turn_11"]),
        "same_1800_motor_outcome_trained_timing": miniature(trials, ["fixed_11", "reward_fixed_direct_11", "reward_fixed_turn_11"]),
        "same_geometric_motor_adaptive_vs_fixed10": miniature(trials, ["turn_11", "turn_11_at10"]),
        "same_direct_motor_adaptive_vs_fixed10": miniature(trials, ["direct_11", "direct_11_at10"]),
        "strong_motor_timing_transfer": miniature(trials, ["strong_fixed_11", "strong_direct_11", "strong_turn_11"]),
        "eight_start_cadence_control": miniature(trials, ["fixed_11", "constant6_11", "reward_fixed_direct_11", "reward_fixed_turn_11"]),
        "pretrained": flow_outcomes,
        "pretrained_additional": flow["additional"],
        "pretrained_task_panels": flow["panels"],
        "pretrained_exact_repeat": read(root / "reader/rollouts/sources.json"),
        "trained_checkpoint_sha256": {k: release[k] for k in ("fixed.pt", "direct.pt", "turn.pt")},
        "displacement": read(native / "displacement/native_scores.json")["modes"],
    }
    source = root.parent / "matched_dual_actor/training_verified.json"
    summary["training_manifest_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.study, args.output)

