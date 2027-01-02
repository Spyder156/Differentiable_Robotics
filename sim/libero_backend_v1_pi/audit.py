"""Build the held table from actually mirrored raw trials and producer receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


COLUMNS = ("family","arm","seed","step","case_id","success","control_steps","plans","gpu_hours",
           "initial_sha256","checkpoint_sha256","raw_sha256")


def update(root, collection="trials", filename="held.csv"):
    registry = root.parent/("extension/confirmation" if collection=="confirmation_trials" else "registry")
    seal = json.loads((registry/"registration.json").read_text())
    held = registry/"held.json"
    assert hashlib.sha256(held.read_bytes()).hexdigest() == seal["files"]["held.json"]
    cases = {c["id"]:c for c in json.loads(held.read_text())["cases"]}
    old = root/filename
    columns=COLUMNS + (("actual_supervised_updates",) if collection=="cost_trials" else ())
    rows = []
    if old.exists():
        with old.open() as stream:
            rows = list(csv.DictReader(stream))
    seen = {(r["arm"], int(r["step"]), r["case_id"]):r["raw_sha256"] for r in rows}
    grouped={}
    for row in rows:
        assert grouped.setdefault(row["case_id"],row["initial_sha256"])==row["initial_sha256"]
    for producer in sorted((root/"native"/collection).glob("*/*/*.json")):
        if producer.stem == "verified" or not producer.with_suffix(".npz").exists():
            continue
        item = json.loads(producer.read_text())
        k = item["arm"],item["step"],item["case_id"]
        if k in seen:
            assert seen[k] == item["raw_sha256"]
            continue
        data = producer.with_suffix(".npz")
        assert hashlib.sha256(data.read_bytes()).hexdigest() == item["raw_sha256"]
        with np.load(data,allow_pickle=False) as d:
            assert json.loads(str(d["case"])) == cases[item["case_id"]]
            assert item["initial_sha256"] == d["initial"][0] and item["checkpoint_sha256"] == str(d["checkpoint_sha256"])
            assert item["success"] == int(d["goal"]) == int(d["flags"].all())
            assert item["control_steps"] == len(d["a"]) and item["plans"] == len(d["plans"])
            assert np.array_equal(np.clip(d["requested"], -1, 1), d["a"])
            if collection == "timing_trials":
                assert np.array_equal(d["launch_tick"],np.arange(0,len(d["a"]),5))
        previous=grouped.setdefault(item["case_id"],item["initial_sha256"])
        if previous!=item["initial_sha256"]:
            detail=dict(collection=collection,case=item["case_id"],arm=item["arm"],step=item["step"],
                        first=previous,current=item["initial_sha256"],raw_sha256=item["raw_sha256"])
            (root/"native"/(collection+"_reset_disagreement.json")).write_text(json.dumps(detail,indent=2))
            raise ValueError("Canonical paired reset changed: "+item["case_id"])
        seen[k] = item["raw_sha256"]
        rows.append({key:item[key] for key in columns})
    temporary = old.with_suffix(".csv.tmp")
    with temporary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(old)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    update(root)
    from source_table import make
    make(root)
    if (root/"native/timing_trials").is_dir():
        update(root, "timing_trials", "timing_fixed5.csv")
    if (root/"native/confirmation_trials").is_dir():
        update(root, "confirmation_trials", "confirmation.csv")
    if (root/"native/cost_trials").is_dir():
        update(root, "cost_trials", "cost_control.csv")
