"""Read only inputs that precede each intervention, and enroll common source pairs."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from bridge import PARENT
from coverage_protocol import COVERAGE, STUDY
from data import read
from protocol import BASE, OUT, save, sha

NATIVE = STUDY / "native/forks"
MOTOR = BASE / "goal_fit/two_11.pt"
FEATURES = ("z_obs", "common", "robot", "plan", "tick", "age")
COSTS = ("steps", "pi_calls", "passes", "inspections")


def roster(part):
    return read(STUDY / "protocol.json")["forks"][part]


def write_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".part")
    with staging.open("wb") as handle:
        np.savez_compressed(handle, **values)
    staging.replace(path)


def arrays(path):
    with np.load(path, allow_pickle=False) as file:
        return {k: file[k] for k in file.files}


def extract(part):
    import torch
    from attention_motor import Refiner
    from time_basis import aligned

    out = COVERAGE / "sensors" / part
    receipt = out / "sensor_lock.json"
    if receipt.exists():
        seal = read(receipt)
        assert sha(out / "observed.npz") == seal["observed"]
        return
    cases = roster(part)
    folder = NATIVE / part / "exposed"
    paths = [folder / (c["id"] + ".npz") for c in cases]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError(f"{len([p for p in paths if p.exists()])}/{len(cases)} {part} sensors")
    torch.set_num_threads(1)
    assert sha(MOTOR) == PARENT
    refiner = Refiner.load(MOTOR, "cpu")
    meta_sha = sha(STUDY / "protocol.json")
    rows, enrolled, digests, errors = [], [], {}, []
    for case, path in zip(cases, paths):
        cid = case["id"]
        digests[cid] = sha(path)
        with np.load(path, allow_pickle=False) as sensor:
            assert str(sensor["id"]) == cid and str(sensor["protocol"]) == meta_sha
            assert str(sensor["model_sha"]) == PARENT
            assert int(sensor["tick"]) == case["fork"] and int(sensor["layout"]) == case["layout"]
            reached = bool(sensor["reached"])
            enrolled.append(dict(**case, reached=reached))
            if not reached:
                continue
            assert np.array_equal(sensor["rgb9"][::2], sensor["rgb5"])
            assert np.array_equal(sensor["rgb5"][-3:], sensor["rgb"]) and int(sensor["age"]) == 4
            refiner.set_goal_text(str(sensor["instruction"]))
            common, windows = aligned(refiner, sensor["rgb5"])
            error = float(np.max(abs(windows[-1] - sensor["z_obs"])))
            assert error < 3e-4 and np.isfinite(common).all()
            errors.append(error)
            rows.append(dict(ids=cid, common=common, plan=sensor["held"],
                             **{k: sensor[k] for k in ("z_obs", "robot", "tick", "age")}))
    assert len(digests) == len(cases) and rows
    write_npz(out / "observed.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    save(out / "enrolled.json", enrolled, True)
    save(receipt, dict(observed=sha(out / "observed.npz"), enrolled=sha(out / "enrolled.json"),
                       registered=len(cases), reached=len(rows), parity_max=max(errors),
                       source_files=digests, protocol=meta_sha, parent=PARENT), True)


def load_sensors(panel):
    if panel == "original_disturbed":
        folder = OUT / "disturbed"
        base = read(folder / "sensor_lock.json")
        timing = read(folder / "time_verified.json")
        assert sha(folder / "observed.npz") == base["observed"]
        assert sha(folder / "time_features.npz") == timing["features"]
        obs = arrays(folder / "observed.npz")
        time = arrays(folder / "time_features.npz")
        assert np.array_equal(obs["ids"], time["ids"])
        obs["common"] = time["common"]
        receipt = dict(base=sha(folder / "sensor_lock.json"), time=sha(folder / "time_verified.json"))
    else:
        folder = COVERAGE / "sensors" / ("test" if panel == "arrival_test" else panel)
        receipt = dict(combined=sha(folder / "sensor_lock.json"))
        base = read(folder / "sensor_lock.json")
        assert sha(folder / "observed.npz") == base["observed"]
        obs = arrays(folder / "observed.npz")
    assert sha(folder / "enrolled.json") == base["enrolled"]
    cases = read(folder / "enrolled.json")
    assert list(obs["ids"]) == [c["id"] for c in cases if c["reached"]]
    assert all(np.isfinite(obs[k]).all() for k in FEATURES)
    return {k: obs[k] for k in ("ids", *FEATURES)}, cases, receipt


def read_native(folder, cases, arms):
    raw = folder / "rewards.json"
    verified = read(folder / "verified.json")
    assert sha(raw) == verified["rewards_sha"]
    table = read(raw)
    table = table["rows"] if isinstance(table, dict) else table
    rows = {r["id"]: r for r in table}
    assert len(rows) == len(table) == len(cases)
    assert set(rows) == {c["id"] for c in cases}
    for c in cases:
        row = rows[c["id"]]
        assert bool(row["reached"]) == bool(c["reached"])
        assert set(arms) <= set(row["arms"])
        for a in arms:
            assert row["arms"][a]["goal"] in (0, 1)
        if not c["reached"]:
            assert len({row["arms"][a]["goal"] for a in arms}) == 1
    return rows, dict(verified=sha(folder / "verified.json"), rewards=sha(raw))


def eligible(cases, rows):
    groups = defaultdict(dict)
    for case in cases:
        group = groups[case["group"]]
        assert case["condition"] not in group
        group[case["condition"]] = case["id"]
    assert all(set(g) == {"clean", "shift"} for g in groups.values())
    return {k: g for k, g in groups.items()
            if all(rows[c]["reached"] and rows[c]["strict"] for c in g.values())}


def cases_xy(obs, rows, ids, options):
    lookup = {k: i for i, k in enumerate(obs["ids"])}
    idx = [lookup[k] for k in ids]
    x = {k: obs[k][idx] for k in FEATURES}
    goals = np.array([[rows[k]["arms"][a]["goal"] for a in ("carry", *options)] for k in ids], int)
    return x, goals[:, 1:] - goals[:, :1]


def input_for(x, mode):
    if mode == "common_turn":
        return {**x, "z_obs": x["common"]}
    return x
