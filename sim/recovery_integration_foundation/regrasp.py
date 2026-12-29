"""Measure observed release and regrasp in ordinary policies with no external retry."""
import argparse
import json
from pathlib import Path

import numpy as np


def stretches(mask, length):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [(int(lo), int(hi)) for lo, hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if hi - lo >= length]


def events(held, rise, actions):
    grips = stretches(held, 3)
    losses = stretches(~held, 5)
    opened = stretches(actions[:, 6] < 0, 2)
    closed = stretches(actions[:, 6] > 0, 2)
    for previous, last in grips:
        for release, end in losses:
            if release < last:
                continue
            for reacquire, stop in grips:
                if reacquire < end:
                    continue
                highs = np.flatnonzero(rise[reacquire:stop] > 0.025)
                if not len(highs):
                    continue
                change = any(max(start, previous) + 2 <= min(open_end, reacquire) and
                             any(max(close_start, min(open_end, reacquire)) + 2 <= min(close_end, stop - 1)
                                 for close_start, close_end in closed) for start, open_end in opened)
                if change:
                    return dict(first_grasp=previous, released=release, regrasp=reacquire,
                                lifted=int(reacquire + highs[0]))
    return None


def audit(root):
    pidir = root / "foundation/results"
    signed = root / "native/intent/test/signed"
    ordinary = root / "native/test/sealed"
    rows = []
    for path in sorted(pidir.glob("*_carry10.npz")):
        case = path.name.removesuffix("_carry10.npz")
        paths = {"pi": path, "act": ordinary / (case + "_carry.npz"), "integrated": signed / (case + ".npz")}
        for arm, trajectory in paths.items():
            with np.load(trajectory) as data:
                if arm == "pi":
                    held, rise = data["grasp"], data["rise"]
                else:
                    target = int(data["truth_target"])
                    held = data["truth_grasp"][:, target]
                    rise = data["truth_rise"][:, target]
                held_runs, gaps = stretches(held, 3), stretches(~held, 5)
                released = any(end <= loss for _, end in held_runs for loss, _ in gaps)
                rows.append(dict(id=case, arm=arm, success=bool(data["success"]), held_then_released=released,
                                 event=events(held, rise, data["a"])))
    assert len(rows) == 270
    counts = {}
    for arm in ("pi", "act", "integrated"):
        panel = [r for r in rows if r["arm"] == arm]
        hits = [r for r in panel if r["event"] is not None]
        counts[arm] = dict(n=len(panel), held_then_released=sum(r["held_then_released"] for r in panel), event=len(hits), event_with_goal=sum(r["success"] for r in hits))
    output = dict(definition="A previous bilateral grasp for at least 3 ticks, loss for 5, a subsequent bilateral grasp for 3 with a target rise above 25 mm, and ordered open and close commands sustained for at least 2 ticks between the grasps and through reacquisition. An observed sequence can also represent normal task progression. This is descriptive, not a count of intentional retries.",
                  counts=counts, rows=rows)
    (root / "foundation/spontaneous_regrasp.json").write_text(json.dumps(output, indent=2) + "\n")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(audit(parser.parse_args().root))
