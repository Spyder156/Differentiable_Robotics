"""Six paired native continuations, each using the same learned recovery motor."""
import argparse
import json
import os
from pathlib import Path
from driver import ROOT, Camera, read_actor
from intention import load
from live import model_sha, vector
from option_rollout import run_one
from stream import finish

def run(width, split):
    spec = json.loads((ROOT/"phase_grid.json").read_text())
    camera = Camera(ROOT/"inputs", Path(os.environ["INERTIA_V1C"]))
    vector.camera = camera
    base = read_actor(ROOT/"bidi_11.pt")
    path = ROOT/"option/option11.pt"
    assert model_sha(path) == spec["actor"] and model_sha(ROOT/"bidi_11.pt") == spec["base_actor"]
    adapter = load(path)
    def case(row):
        common = None
        for tick in [None, *spec["grid"]]:
            mode = "carry" if tick is None else f"tick_{tick}"
            result = yield from run_one(row, mode, base, adapter, camera, common, spec["actor"],
                prefix_root="phase_grid", grid=spec["grid"], forced_tick=tick)
            if tick is None:
                common = result
    selected = [r for r in spec["rows"] if r["split"] == split]
    vector(selected, width, case)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["source","test"])
    p.add_argument("--width", type=int, default=2)
    args = p.parse_args()
    try:
        run(args.width, args.split)
    finally:
        finish()
