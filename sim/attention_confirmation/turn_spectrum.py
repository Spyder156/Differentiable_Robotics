"""Measure concentration of saved held-out turns in their native coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np


def spectrum(vectors):
    eigenvalues = np.linalg.eigvalsh(np.cov(vectors.T)).clip(0)[::-1]
    shares = eigenvalues / eigenvalues.sum()
    return {
        "coordinates": len(shares),
        "top_three_share": float(shares[:3].sum()),
        "directions_for_90_percent": int(np.searchsorted(shares.cumsum(), 0.9) + 1),
        "participation_rank": float(1 / (shares @ shares)),
    }


def analyze(root):
    records = {}
    for path in sorted((root / "cameras").glob("*/fit/frozen_*.npz")):
        mode = path.parents[1].name
        seed = path.stem.split("_")[-1]
        with np.load(path, allow_pickle=False) as data:
            turn = data["turn"].astype(np.float64)
            task = data["task"]
        if turn.shape != (660, 96) or len(np.unique(task)) != 12:
            raise ValueError(f"Unexpected held turn panel in {path.name}")
        all_windows = spectrum(turn)
        archived = json.loads(path.with_suffix(".json").read_text())
        if not np.isclose(all_windows["participation_rank"], archived["turn_participation_rank"]):
            raise ValueError(f"Could not reproduce archived spectrum in {path.name}")
        for instruction in np.unique(task):
            rows = task == instruction
            turn[rows] -= turn[rows].mean(axis=0)
        records.setdefault(mode, {})[seed] = {
            "all_windows": all_windows, "within_instruction": spectrum(turn),
        }
    if len(records) != 4 or any(len(seeds) != 3 for seeds in records.values()):
        raise ValueError("Expected four matched conditions and three seeds each")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root), indent=2, allow_nan=False))
