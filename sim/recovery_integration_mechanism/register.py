"""Freeze a feedback-by-rewind diagnostic before running any of its new branches."""
import hashlib
import json
import sys
from pathlib import Path

ARMS = ("carry", "forward_pose", "forward_image_pose", "rewind_pose", "rewind_image_pose")
MODES = ("nominal", "offset_near", "offset_far", "slick", "slip")

def register(archive, dest):
    early = archive.parent / "recovery_early"
    rows = {}
    for folder in (early, archive):
        for line in (folder / "test/cases.jsonl").read_text().splitlines():
            row = json.loads(line)
            rows[row["id"]] = row
    prior = list(rows.values())
    assert len(prior) == 90
    goals = json.loads((archive / "union_goals.json").read_text())
    assert set(goals) == set(rows)
    for row in prior:
        row["cohort"] = "archived_layout"
    for source in sorted(prior, key=lambda x: x["id"]):
        if source["mode"] != "nominal" or source["init"] != 17:
            continue
        for init in (12, 46):
            name = f"{source['task_name']}_i{init:02}"
            seed = int(hashlib.sha256(("mechanism-fresh-layout-" + name).encode()).hexdigest()[:8], 16)
            for mode in MODES:
                key = name + "_" + mode
                rows[key] = dict(source, id=key, init=init, group=name, mode=mode, seed=seed, cohort="fresh_layout")
    assert len(rows) == 180
    dest.mkdir(parents=True, exist_ok=True)
    spec = dict(arms=ARMS, rows=sorted(rows.values(), key=lambda r: (r["task_name"], r["cohort"], r["init"], r["mode"])),
        design="At source close minus six ticks, cross phase restart with one-time camera registration of the remaining source trajectory. Both are tested with full pose feedback throughout tracking. Continue its original open-loop suffix as the fifth control. Reference phase and grasp annotations supplied in every appropriate arm. Finishing the native instruction within its standard horizon is the primary metric. All five arms share the exact prefix and encounter the same exogenous perturbation by absolute time. Forward arms begin measured-pose feedback at the early decision; the image is measured at age eight for both image arms. Their physical pose can differ by then. This is a controlled diagnostic using the same reference skill, separate from the independently evaluated ACT. Prespecified nine tasks, two original and two new layouts each, five disturbances. All results broken out by cohort; do not use diagnostic outcomes to select on these layouts.")
    raw = json.dumps(spec, sort_keys=True, indent=2) + "\n"
    path = dest / "protocol.json"
    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)

if __name__ == "__main__":
    register(Path(sys.argv[1]), Path(sys.argv[2]))
