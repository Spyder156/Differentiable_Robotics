"""Verify the exact neutral clock, paired official cases and signed whole-task differences."""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(None)
def ways(ticks, chunks):
    if chunks == 0:
        return int(ticks == 0)
    if ticks < chunks or ticks > 20 * chunks:
        return 0
    return sum(ways(ticks - n, chunks - 1) for n in range(1, 21))


def validate_clock(tape, noise):
    openings = set(tape["launch"].tolist())
    last = -1
    for t in range(len(tape["action"])):
        phase = t % 60
        if phase == 0:
            remaining = 6
            expected, probability = True, None
        else:
            age = t - last
            assert int(tape["left"][t]) == remaining and int(tape["age"][t]) == age
            now = ways(60 - phase, remaining) if remaining > 0 and age <= 20 else 0
            if remaining == 0:
                later = int(age + 60 - phase <= 20)
            else:
                later = sum(ways(60 - phase + age - length, remaining)
                            for length in range(age + 1, 21))
            assert now + later > 0
            probability = now / (now + later) if now and later else None
            if probability is None:
                expected = bool(now)
            else:
                key = f"act-full/{noise}/2/{t}/hazard".encode()
                seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
                uniform = np.random.default_rng(seed).random()
                expected = uniform < probability
        opened = t in openings
        assert bool(tape["optional"][t]) == (probability is not None)
        assert opened == bool(tape["renew"][t]) == expected
        if probability is not None:
            logp = math.log(probability if opened else 1 - probability)
            assert abs(logp - float(tape["clp"][t])) < 2e-5
        if opened:
            remaining -= 1
            last = t


def summarize(root):
    here = root / "neutral_clock"
    lock = read(here / "weight_lock.json")
    assert read(here / "native_complete.json")["held"] == 80
    assert lock["protocol"] == sha(here / "code/neutral_protocol.json")
    assert lock["checkpoint"] == sha(root / "models/geometry_return_40000.pt")
    assert lock["roster"] == sha(root / "wide/roster.json")
    cases = read(root / "wide/roster.json")["cases"]
    assert len(cases) == len({c["id"] for c in cases}) == 80
    assert {c["layout"] for c in cases} == {25, 49}
    groups = defaultdict(list)
    rows = []
    hist = [Counter(), Counter()]
    directions = ("learned", "neutral")
    for case in cases:
        cid = case["id"]
        paths = [root / "wide/runs/held/geometry_return" / (cid + ".npz"),
                 here / "runs" / (cid + ".npz")]
        reports = [read(p.with_suffix(".json")) for p in paths]
        assert len({(r["initial_sha256"], r["sensors_sha256"]) for r in reports}) == 1
        assert all(r["case_id"] == cid and r["noise"] == case["noise"] and
                   r["checkpoint_sha256"] == lock["checkpoint"] and
                   r["success"] == int(all(r["goals"])) and r["raw_sha256"] == sha(p)
                   for r, p in zip(reports, paths))
        row = {"case_id": cid, "initial_sha256": reports[0]["initial_sha256"]}
        with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
            validate_clock(b, case["noise"])
            for j, (name, data, report) in enumerate(zip(directions, (a, b), reports)):
                count = len(data["action"])
                starts = data["launch"]
                assert report["controls"] == count and len(starts) == report["plans"]
                lengths = np.diff(np.r_[starts, count])
                assert lengths.min() >= 1 and lengths.max() <= 20
                for k in range(count // 60):
                    assert int(np.sum((starts >= 60*k) & (starts < 60*(k+1)))) == 6
                hist[j].update(map(int, lengths))
                for field in ("success", "controls", "plans", "raw_sha256"):
                    row[f"{name}_{field}"] = report[field]
            count = min(len(a["action"]), len(b["action"]))
            diff = np.flatnonzero(a["renew"][:count] != b["renew"][:count])
            k = int(diff[0]) if len(diff) else count
            row.update(common_prefix=k, first_different_timing=k if len(diff) else None,
                       prefix_action_max=float(np.abs(a["action"][:k] - b["action"][:k]).max(initial=0)),
                       prefix_proprio_max=float(np.abs(a["realq"][:k] - b["realq"][:k]).max(initial=0)))
        row["delta"] = row["learned_success"] - row["neutral_success"]
        groups[(case["suite"], case["task"])].append(row["delta"])
        rows.append(row)
    assert len(groups) == 40 and all(len(ds) == 2 for ds in groups.values())
    differences = [np.mean(ds) for ds in groups.values()]
    interval = 100 * np.quantile(np.random.default_rng(911).choice(differences, (10000, 40)).mean(axis=1), [.025, .975])
    with (here / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    stats = dict(held=80, learned_only=sum(r["delta"] > 0 for r in rows),
                 neutral_only=sum(r["delta"] < 0 for r in rows),
                 difference_pp=100 * np.mean(differences), interval_pp=interval.tolist(),
                 exact_prefixes=sum(r["prefix_action_max"] == r["prefix_proprio_max"] == 0 for r in rows))
    for name, histogram in zip(directions, hist):
        stats[name] = dict(solves=sum(r[name + "_success"] for r in rows),
                           calls_per100=100 * sum(r[name + "_plans"] for r in rows) / sum(r[name + "_controls"] for r in rows),
                           interval_histogram=dict(sorted(histogram.items())))
    (here / "scores.json").write_text(json.dumps(stats, indent=2) + "\n")
    temp = here / "verification.tmp"
    temp.write_text(json.dumps(dict(held=80, **lock, paired_sha256=sha(here / "paired.csv"),
                                    scores_sha256=sha(here / "scores.json")), indent=2) + "\n")
    temp.replace(here / "verified.json")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--wait", action="store_true", help="Wait for both complete raw archives on the HDD")
    args = parser.parse_args()
    if args.wait:
        folder = args.root / "neutral_clock"
        deadline = read(args.root / "worker/clock.json")["deadline_epoch"] + 900
        while not (folder / "verified.json").exists():
            if time.time() > deadline:
                print("Study ended before all 80 paired tapes reached the HDD", flush=True)
                break
            if ((folder / "native_complete.json").exists()
                    and len(list((folder / "runs").glob("*.npz"))) == 80
                    and len(list((args.root / "wide/runs/held/geometry_return").glob("*.npz"))) == 80):
                print(json.dumps(summarize(args.root)), flush=True)
                break
            time.sleep(40)
    else:
        print(json.dumps(summarize(args.root)))
