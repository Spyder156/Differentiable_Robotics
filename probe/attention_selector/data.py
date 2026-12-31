"""Read strictly isolated sensor inputs; source/target rewards use a separate file."""
import json
from pathlib import Path
import numpy as np

FEATURES = ("z_obs", "h", "robot", "plan", "tick", "age")
FIELDS = (*FEATURES, "ids", "group", "suite", "layout", "stratum")


def load_observed(path):
    with np.load(path, allow_pickle=False) as f:
        unexpected = set(f.files) - set(FIELDS)
        if unexpected:
            raise ValueError(f"Unexpected fields in sensor-only file: {sorted(unexpected)}")
        x = {key: f[key] for key in FIELDS}
    n = len(x["ids"])
    assert len(set(x["ids"])) == n and all(len(v) == n for v in x.values())
    assert x["z_obs"].shape == (n, 3, 96) and x["h"].shape == (n, 10, 96)
    assert x["robot"].shape == (n, 15) and x["plan"].shape == (n, 10, 7)
    assert all(np.isfinite(x[k]).all() for k in FEATURES)
    assert np.all(x["age"]>=0) and np.all(x["tick"]>=x["age"])
    return x


def read(path):
    return json.loads(Path(path).read_text())


def reward_rows(path):
    # Canonical schema. Presence of simulator release marker is verified by the producer adapter.
    r = read(path)
    assert set(("carry","extra_pass","refresh")).issubset(r["arms"])
    assert isinstance(r["rows"], dict) and len(r["rows"]) == len(set(r["rows"]))
    return r


def training_labels(x, rewards):
    arms = rewards["arms"]; rows = rewards["rows"]
    index = [arms.index(name) for name in ("carry","extra_pass","refresh")]
    valid = np.array([bool(rows[k]["strict"]) and bool(rows[k]["reached"]) for k in x["ids"]])
    goals = np.array([[rows[k]["goals"][i] for i in index] for k in x["ids"]])
    assert np.isin(goals, (0,1)).all()
    y = goals[:,1:] - goals[:,:1]
    return y, valid


def audit_splits(fit, val, test=None):
    assert not set(fit["ids"]) & set(val["ids"])
    assert not set(fit["layout"]) & set(val["layout"])
    if test is not None:
        assert not set(test["ids"]) & (set(fit["ids"]) | set(val["ids"]))
        assert not set(test["group"]) & (set(fit["group"]) | set(val["group"]))
        assert not set(test["layout"]) & (set(fit["layout"]) | set(val["layout"]))
