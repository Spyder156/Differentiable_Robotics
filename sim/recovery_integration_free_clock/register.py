"""Register native recovery opportunities independent of task phase."""
import argparse
import hashlib
import json
from pathlib import Path

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def register(root):
    primary = root / "native/protocol.json"
    intent = root / "native/intent/protocol.json"
    base = json.loads(primary.read_text())
    calibration = json.loads(intent.read_text())["calibration_layouts"]
    assert 22 in calibration
    assert 49 not in base["excluded"] + base["layouts"]["test"] + base["layouts"]["source"] + calibration
    rows = []
    for split, layout in [("source", 22), ("test", 49)]:
        template = {r["task_name"]: r for r in base["rows"] if r["split"] == split}
        for mode in ("nominal", "offset_far"):
            for task, row in sorted(template.items()):
                seed = int(hashlib.sha256(f"native-recovery-seed/{task}/{layout}".encode()).hexdigest()[:8], 16)
                rows.append(dict(row, id=f"{task}_i{layout:02}_{mode}", split=split, mode=mode, init=layout, seed=seed))
    assert len(rows) == 30
    spec = dict(rows=rows, grid=[15,35,55,75,95], source_layout=22, test_layout=49,
        actor=sha(root/"native/intent/models/option11.pt"), base_actor=base["actor_sha256"], parent=sha(primary),
        intervention="At most one activation of the persistent learned intention at a globally fixed opportunity. Subsequent ordered plans update on observations at the ordinary cadence. Simulator phase annotations do not enter the schedule or policy.",
        comparison="Twelve source and eighteen test starts. Six native continuations each. Use signed full-dimensional turns, direct learned gate and source-best single time/carry. Freeze all selections from untouched trajectories before reading held-out returns.",
        outcome="Paired full-task success, upgrades and regressions, calls, attainable headroom, held-out instruction and disturbance strata. One held-out layout with eighteen distinct starts.")
    out = root / "phase_grid/protocol.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        assert json.loads(out.read_text()) == spec
    else:
        out.write_text(json.dumps(spec, indent=2) + "\n")
    print(sha(out), len(rows))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    register(p.parse_args().root)
