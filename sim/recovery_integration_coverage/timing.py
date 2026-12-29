"""Transfer the original retry selectors to a broader motor at the same late opportunity."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recovery_integration_model"))
from gate import Gate


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def seal(path, record):
    if path.exists():
        assert read(path) == record, path
    else:
        path.write_text(json.dumps(record, indent=2) + "\n")


def select(root):
    folder = root / "coverage"
    gates = root / "native/intent/gates/gates.pt"
    lookup = root / "native/intent/instruction_lookup_lock.json"
    spec = read(folder / "protocol.json")
    seal(folder / "timing_protocol.json", {
        "cases": [r["id"] for r in spec["target"]],
        "weights": digest(gates), "instruction_counts": digest(lookup), "implementation": digest(Path(__file__)),
        "decision": "At the single late opportunity apply the frozen original signed or direct ensemble with threshold zero. An instruction-only comparator selects late if its original source count exceeds carry. Unknown instructions use the global source counts. Ties or unavailable opportunities continue. All three selectors use identical decisions across the three learned motors.",
        "measure": "Reconstruct goal counts from real controlled alternatives. Report choices and paired gains and losses for every motor. This evaluates transfer of a selector fitted with the original recovery motor.",
    })
    counts = read(lookup)["task_success_counts"]
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    checkpoint = torch.load(gates, weights_only=True, map_location="cpu")
    heads = {}
    for name in ("signed", "direct"):
        heads[name] = []
        for params in checkpoint["models"]["learned_option"][name]:
            model = Gate(name, checkpoint["norm"]).eval()
            model.load_state_dict(params)
            heads[name].append(model)
    decisions = {}
    for row in spec["target"]:
        key = row["id"]
        path = folder / "test/features" / (key + ".npz")
        while not path.exists():
            time.sleep(2)
        with np.load(path) as data:
            assert str(data["id"]) == key
            available = bool(data["available"][1])
            args = [torch.from_numpy(data[k][1:2]).float() for k in ("emission", "queue", "age")]
            args.append(torch.from_numpy(data["language"][None]).float())
        with torch.inference_mode():
            scores = {k: float(torch.stack([model(*args) for model in group]).mean()) for k, group in heads.items()}
        votes = {k: available and value > 0 for k, value in scores.items()}
        success = counts.get(row["meta"]["instruction"], counts["*"])
        votes["instruction"] = available and success[2] > success[0]
        decisions[key] = dict(scores=scores, choices=votes, available=available, features=digest(path))
    seal(folder / "timing_decisions.json", decisions)


def measure(root):
    folder = root / "coverage"
    decisions = read(folder / "timing_decisions.json")
    rows = read(folder / "summary.json")["rows"]
    assert set(decisions) == {r["id"] for r in rows}
    report = {}
    for motor in ("late_original", "late_supported", "late_expanded"):
        report[motor] = {}
        for name in ("signed", "direct", "instruction"):
            paired = []
            for row in rows:
                enter = decisions[row["id"]]["choices"][name]
                ordinary = row["arms"]["carry"]["goal"]
                actual = row["arms"][motor if enter else "carry"]["goal"]
                paired.append((enter, ordinary, actual))
            report[motor][name] = {
                "n": len(paired), "entered": sum(e for e, _, _ in paired),
                "goal": sum(a for _, _, a in paired),
                "gained": sum(a > b for _, b, a in paired),
                "lost": sum(a < b for _, b, a in paired),
            }
    seal(folder / "timing_summary.json", {"decisions": digest(folder / "timing_decisions.json"), "motors": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("select", "measure"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    (select if args.operation == "select" else measure)(args.root)
