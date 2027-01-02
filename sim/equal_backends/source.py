"""Lock a task-balanced subset of the historical from-scratch LIBERO split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def write(path, data):
    raw = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != raw:
        raise RuntimeError(f"Existing registration differs: {path}")
    if not path.exists():
        path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def register(split_file, destination):
    destination.mkdir(parents=True, exist_ok=True)
    source = json.loads(split_file.read_text())["splits"]
    full, pilot = [], []
    for split, limit in (("train", 10), ("validation", 2)):
        rows = [dict(id=r["id"], task=r["task"], split=split) for r in source[split]]
        full.extend(sorted(rows, key=lambda r: r["id"]))
        for task in sorted({r["task"] for r in rows}):
            group = [r for r in rows if r["task"] == task]
            group.sort(key=lambda r: hashlib.sha256(f"equal-backends-v1/{r['id']}".encode()).digest())
            pilot.extend(group[:limit])
    assert len(full) == 1314 and len({r["id"] for r in full}) == len(full)
    assert {r["task"] for r in full} == set(range(10,40))
    assert Counter(r["split"] for r in pilot)["train"] == 300
    checksum = write(destination/"episodes.json", pilot)
    complete = write(destination/"full_episodes.json", full)
    note = dict(revision="a4336d589d589045d1c56423ffdf3b88a0e19b1f", historical_split_sha256=hashlib.sha256(split_file.read_bytes()).hexdigest(),
                pilot_sha256=checksum, full_reference_sha256=complete, counts=dict(Counter(r["split"] for r in pilot)),
                tasks={split:sorted({r["task"] for r in pilot if r["split"] == split}) for split in ("train","validation")},
                instructions="Use episodes.json for paired pilot training, fit normalizations on its training rows, and keep validation separate. The full reference is recorded for provenance.")
    write(destination/"registration.json", note)
    print(note["counts"], checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_file", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    register(args.split_file, args.destination)
