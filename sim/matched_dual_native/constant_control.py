"""Run the identical fixed ACT with a predeclared second call at phase six."""
import argparse
import hashlib
import json
from pathlib import Path

import rollouts_next as engine

TAG = "constant6_11"
PARENT = "c6b8dc6c13e31ed50e8081f2fe5117d3c2a06eba6d523cdd05000d7a17c998ef"


class ConstantSix(engine.ActorPolicy):
    def step(self, front, wrist, q, prev, language, tick, force_second=None):
        action, info = super().step(front, wrist, q, prev, language, tick, force_second=6)
        assert info["start"] == (int(tick) % 20 in (0, 6))
        return action, info


def select(spec, root, done, primary_only):
    cases = spec["cases"][:8]
    # Load the longest-horizon tasks first. All eight are scored together.
    cases = sorted(cases, key=lambda row: (row["suite"] != "10", row["id"]))
    eligible = [c for c in cases if (TAG, c["id"]) not in done]
    return (TAG, eligible) if eligible else (None, [])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--until", type=float, required=True)
    a = p.parse_args()
    assert engine.sha(a.root/"models/fixed_11.pt") == PARENT
    spec = json.loads((a.root/"constant6_control.json").read_text())
    assert spec["implementation_sha256"] == engine.sha(Path(__file__))
    engine.ActorPolicy = ConstantSix
    engine.select = select
    engine.weight_for = lambda name: "fixed_11" if name == TAG else None
    engine.run(a.root, a.port, a.width, a.until, False)
