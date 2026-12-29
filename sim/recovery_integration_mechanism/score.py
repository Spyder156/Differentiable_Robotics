"""Audit complete native histories and estimate paired effects over task identities."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def compare(panel, first, second):
    def gap(r):
        return int(r["arms"][first]["goal"]) - int(r["arms"][second]["goal"])
    gaps = np.array([gap(r) for r in panel])
    tasks = sorted({r["task"] for r in panel})
    clusters = np.array([np.mean([gap(r) for r in panel if r["task"] == t]) for t in tasks])
    boot = np.random.default_rng(32201).choice(clusters, (20000, len(tasks))).mean(1)
    return dict(first=first, second=second, wins=int((gaps > 0).sum()),
                losses=int((gaps < 0).sum()), net_pp=100 * float(gaps.mean()),
                task_interval_pp=(100 * np.quantile(boot, [.025, .975])).tolist())


def main(root, old_goals):
    spec = json.loads((root / "protocol.json").read_text())
    archive = json.loads(old_goals.read_text())
    rows = []
    agreement = {}
    for case in spec["rows"]:
        base = None
        record = dict(id=case["id"], task=case["task_name"], cohort=case["cohort"],
                      mode=case["mode"], init=case["init"], arms={})
        for arm in spec["arms"]:
            path = root / "results" / (case["id"] + "_" + arm + ".npz")
            with np.load(path) as f:
                decision = int(f["decision"])
                invariant = (str(f["initial"]), str(f["prefix"]))
                prior = f["actions"][:decision]
                if base is None:
                    base = invariant, prior
                assert invariant == base[0] and np.array_equal(prior, base[1]), (case["id"], arm)
                assert len(f["q"]) == len(f["actions"]) + 1
                g = bool(f["success"])
                record["arms"][arm] = dict(goal=g, held_lift=bool((f["grasp"] & (f["height"] >= .025)).any()),
                      ticks=len(f["actions"]), offset_mm=float(1000 * np.linalg.norm(f["offset"][:2])))
                if case["id"] in archive and arm in ("carry", "rewind_image_pose"):
                    old = "carry" if arm == "carry" else "early_retry"
                    agreement.setdefault(arm, []).append(g == bool(archive[case["id"]][old]))
        rows.append(record)
    panels = {}
    for name in ("archived_layout", "fresh_layout"):
        cases = [r for r in rows if r["cohort"] == name]
        panels[name] = dict(n=len(cases), goals={a:sum(r["arms"][a]["goal"] for r in cases) for a in spec["arms"]},
                       lifts={a:sum(r["arms"][a]["held_lift"] for r in cases) for a in spec["arms"]},
                       comparisons=[compare(cases, b, a) for a,b in itertools.combinations(spec["arms"],2)])
    out = dict(physical_branches=len(rows)*len(spec["arms"]), matched_prefix_cases=len(rows),
               prior_terminal_reproductions={a:[sum(v),len(v)] for a,v in agreement.items()}, panels=panels, rows=rows)
    (root/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v["goals"] for k,v in panels.items()}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
