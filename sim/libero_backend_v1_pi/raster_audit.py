"""Audit actual initial stereo draws and all source/held reset replications on the HDD."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def audit_record(directory, metrics):
    draws = metrics.get("raster_draws", [])
    if not draws:
        assert max(metrics["pixel_max"]) <= 1
        return 1
    assert metrics["raster_route"] == "official_reset_and_ten_settles"
    assert 1 <= len(draws) <= 8 and max(draws[-1]["pixel_max"]) <= 1
    assert all(max(d["pixel_max"]) > 1 for d in draws[:-1])
    assert draws[-1]["raw_cameras"] == metrics["raw_cameras"]
    assert draws[-1]["differing_pixels"] == metrics["differing_pixels"]
    stages = draws[0]["settle_physics"]
    assert len(stages) == 11 and stages[-1] == metrics["physics"]
    for i, d in enumerate(draws, start=1):
        assert d["number"] == i and d["settle_physics"] == stages
        assert d["physics_before"] == d["physics_after"] == metrics["physics"]
    if len(draws) > 1:
        with np.load(directory / "first_stereo.npz", allow_pickle=False) as canonical:
            ref = canonical["images"].astype(np.int16)
        for d in draws:
            p = directory / d["file"]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == d["sha256"]
            with np.load(p, allow_pickle=False) as f:
                rgb = f["images"]
                assert [digest(im) for im in rgb] == d["raw_cameras"]
                diff = np.abs(rgb.astype(np.int16) - ref)
                assert diff.max(axis=(1,2,3)).tolist() == d["pixel_max"]
                assert np.any(diff != 0, axis=-1).sum(axis=(1,2)).tolist() == d["differing_pixels"]
    return len(draws)


def summarize(root):
    groups = {}
    for collection in ("trials", "timing_trials", "confirmation_trials", "cost_trials", "source"):
        outcomes = Counter()
        cases = []
        if collection == "source":
            files = (root / "return_evidence").glob("*/*/batch*/*_t*_i*.json")
        else:
            files = (root / "native" / collection).glob("*/*/*_t*_i*.json")
        for file in sorted(files):
            data = json.loads(file.read_text())
            if data.get("goal", True) is None or "reset_metrics" not in data:
                continue
            n = audit_record(root / "native/scenes_v2" / file.stem, data["reset_metrics"])
            outcomes[n] += 1
            if n > 1:
                cases.append({"record": str(file.relative_to(root)), "official_reset_draws": n})
        groups[collection] = {"records": sum(outcomes.values()), "attempt_counts": dict(outcomes),
                              "retried": cases}
    audit = root / "native/raster_audit.json"
    tmp = audit.with_suffix(".partial")
    tmp.write_text(json.dumps(groups, indent=2))
    tmp.replace(audit)
    return groups


if __name__ == "__main__":
    import sys
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
