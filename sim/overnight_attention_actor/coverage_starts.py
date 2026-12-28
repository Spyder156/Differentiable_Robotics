"""Audit the recorded start observations of the selected source support demonstrations."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np


def audit(root):
    study = root / "coverage"
    design = json.loads((study / "protocol.json").read_text())
    wanted = {item["file"]: int(task) for task, rows in design["selected"].items() for item in rows}
    sources = {}
    with tarfile.open(root / "data.tar") as archive:
        for entry in archive:
            name = Path(entry.name).name
            if name in wanted:
                with np.load(io.BytesIO(archive.extractfile(entry).read())) as record:
                    assert int(record["task_index"]) == wanted[name]
                    sources[name] = (record["trained"][0].astype("f"),record["state"][0].astype("f"))
    assert len(sources) == 50
    pairs = []
    for case in design["cases"]:
        if case["suite"] != "10":
            continue
        name = f"10_t{case['task']:02d}_i{case['init']:02d}_no_extra_11.npz"
        with np.load(study / "native" / name) as native:
            z = native["z"][0].astype("f")
            q = native["q"][0].astype("f")
        for episode in design["selected"][str(case["task"])]:
            match_z, match_q = sources[episode["file"]]
            pairs.append(dict(task=case["task"],init=case["init"],episode=episode["file"],
                same_observed_state=bool(np.array_equal(q,match_q)),
                same_camera_embedding=bool(np.array_equal(z,match_z)),
                camera_rms=float(np.sqrt(np.mean(np.square(z-match_z)))),
                robot_max_abs=float(np.max(np.abs(q-match_q)))))
    assert len(pairs)==100
    out=dict(physical_starts=20,support_demonstrations=50,comparisons=100,
             same_recorded_state_and_camera=sum(p["same_observed_state"] and p["same_camera_embedding"] for p in pairs),
             same_measured_state=sum(p["same_observed_state"] for p in pairs),
             same_cached_camera=sum(p["same_camera_embedding"] for p in pairs),pairs=pairs,
             scope="Compares the 2,304-D cached exterior feature and eight-value measured state at the first recorded source control and first native policy control, within the same task. Camera arithmetic and stabilization can differ across collection pipelines. Distinct recorded inputs do not prove disjoint hidden scene layouts; no full demonstration simulator-state hash exists in this cache.")
    (study / "source_start_audit.json").write_text(json.dumps(out,indent=2))
    print(out["comparisons"],"within-task source/native comparisons;",out["same_recorded_state_and_camera"],"identical recorded inputs")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path)
    audit(parser.parse_args().root)
