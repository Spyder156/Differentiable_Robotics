"""Preserve the original forty-source native_return128 physical cohort before its matched redo."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


EXPECTED = "97826d8abbaf4370e58a6f98ad2a6840376e04b7ccb051144389648458ddd088"


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        while data := stream.read(2 << 20):
            h.update(data)
    return h.hexdigest()


def run(root, update_table):
    suffix = Path("native_return/step000128")
    old = root / "native/trials" / suffix
    dest = root / "native/sensitivity_unmatched_source" / suffix
    folder = dest if dest.exists() else old
    source = folder / "verified.json"
    assert sha(source) == EXPECTED
    seal = json.loads(source.read_text())
    assert seal["cases"] == len(seal["files"]) == 80
    for case, expected in seal["files"].items():
        receipt = json.loads((folder / (case + ".json")).read_text())
        assert sha(folder / (case + ".npz")) == receipt["raw_sha256"] == expected
        assert receipt["checkpoint_sha256"] == seal["checkpoint_sha256"]
    if folder == old:
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.rename(old, dest)
    if update_table:
        path = root / "held.csv"
        with path.open() as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        def original(r):
            return r["arm"] == "native_return" and r["step"] == "128" and r["checkpoint_sha256"] == seal["checkpoint_sha256"]
        saved = [r for r in rows if original(r)]
        sensitivity = root / "unmatched_source128_held.csv"
        if saved:
            assert len(saved) == 80 and all(seal["files"][r["case_id"]] == r["raw_sha256"] for r in saved)
            for target, group in ((sensitivity, saved), (path, [r for r in rows if not original(r)])):
                temp = target.with_suffix(".separate")
                with temp.open("w") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(group)
                temp.replace(target)
        assert sensitivity.is_file()
    return {"preserved":80,"official_successes":sum(json.loads((dest/(k+".json")).read_text())["success"] for k in seal["files"]),
            "checkpoint_sha256":seal["checkpoint_sha256"],"producer_sha256":EXPECTED}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.table)))
