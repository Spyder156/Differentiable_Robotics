"""Verify cue timing, schedule coverage and physical outcomes for the same-scene clock controls."""
from pathlib import Path
import json
import hashlib
from collections import Counter

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    forward = (root / "tape_replication.json").is_file()
    trained = root.parent / "anticipation"
    source = root if forward else trained
    if forward:
        verify_roster(root, trained)
    rows = []
    for path in sorted((root / "native").glob("*/*.npz")):
        family = path.parent.name
        with np.load(path) as trial:
            c = json.loads(str(trial["case"]))
            mode, arm = str(trial["mode"]), str(trial["rule"])
            if arm not in ("clean", "opposite"):
                continue
            live_path = source / "native" / family / f"{c['id']}_{mode}_live.npz"
            peer = live_path.with_name(str(trial["donor_name"]))
            assert digest(live_path) == str(trial["live_sha"]) and digest(peer) == str(trial["donor_sha"])
            with np.load(live_path) as live, np.load(peer) as tape:
                assert str(live["model_sha"]) == str(trial["model_sha"]) == str(tape["model_sha"])
                p = json.loads(str(tape["case"]))
                assert (p["suite"], p["task"], p["init"]) == (c["suite"], c["task"], c["init"])
                assert p["dy"] == (0 if arm == "clean" else -c["dy"])
                end = int(trial["steps"])
                support = int(tape["steps"])
                assert support == int(trial["observed_support"])
                cuts = trial["start"]
                known = min(end, support)
                assert np.array_equal(cuts[cuts < known], tape["start"][tape["start"] < known])
                owner = np.searchsorted(cuts, np.arange(end), side="right") - 1
                age = np.arange(end) - cuts[owner]
                assert np.array_equal(trial["plans"][owner, age], trial["a"])
                threshold = json.loads((trained / "runs" / f"{mode}_{family.split('seed')[-1]}" / "step9600.json").read_text())["calibration"]["threshold"]
                elapsed = np.r_[0, age[:-1]+1]
                elected = (elapsed == 20) | ((elapsed >= 3) & (elapsed < 20) & (trial["scores"] > threshold))
                assert np.array_equal(cuts[cuts >= support], np.flatnonzero(elected & (np.arange(end) >= support)))
                assert live["initial"][0] == trial["initial"][0]
                pulse = json.loads(str(trial["movement"]))["first_changed_observation"]
                strict = (np.array_equal(trial["signatures"][:pulse+1], live["signatures"][:pulse+1])
                          and np.array_equal(trial["a"][:pulse], live["a"][:pulse])
                          and np.array_equal(trial["initial"], live["initial"]))
                assert strict == bool(trial["exact_through_pulse"])
                n = min(end, int(live["steps"]))
                ts = np.arange(n)
                diffs = np.flatnonzero(np.isin(ts, cuts) != np.isin(ts, live["start"]))
                rows.append(dict(group=c.get("group", "discovery"), case=c["id"], suite=c["suite"], task=c["task"], seed=int(family.split("seed")[-1]),
                                 mode=mode, arm=arm, strict=strict, live=int(live["success"]), replay=int(trial["success"]),
                                 live_calls=len(live["start"]), calls=len(cuts), live_steps=int(live["steps"]), steps=end,
                                 support=support, first_change=int(diffs[0]) if len(diffs) else None,
                                 pulse=pulse, replay_ended_in_support=end <= support))
    summaries = {}
    for group in sorted({r["group"] for r in rows}):
        cohort = [r for r in rows if r["group"] == group]
        results = {}
        for mode in ("turn", "direct"):
            for arm in ("clean", "opposite"):
                subset = [r for r in cohort if r["mode"] == mode and r["arm"] == arm]
                counts = Counter((r["suite"], r["task"]) for r in subset)
                assert len(subset) == 72 and set(counts.values()) == {12}
                effects = [np.mean([r["live"]-r["replay"] for r in subset if (r["suite"], r["task"]) == key])
                           for key in counts]
                results[f"{mode}/{arm}"] = dict(n=len(subset), live=sum(r["live"] for r in subset),
                        replay=sum(r["replay"] for r in subset), only_live=sum(r["live"] > r["replay"] for r in subset),
                        only_replay=sum(r["live"] < r["replay"] for r in subset), strict=sum(r["strict"] for r in subset),
                        entire_tape_supported=sum(r["replay_ended_in_support"] for r in subset), interval_pp=interval(effects))
        for arm in ("clean", "opposite"):
            contrasts = {}
            for mode in ("turn", "direct"):
                contrasts[mode] = {(r["case"], r["seed"]):r for r in cohort if r["mode"] == mode and r["arm"] == arm}
            ds = {}
            for key, a in contrasts["turn"].items():
                b = contrasts["direct"][key]
                ds.setdefault((a["suite"], a["task"]), []).append(a["live"]-a["replay"]-b["live"]+b["replay"])
            effects = [np.mean(items) for items in ds.values()]
            results[f"interaction/{arm}"] = dict(difference_pp=float(100*np.mean(effects)), interval_pp=interval(effects))
        summaries[group] = results
    result = dict(groups=summaries if forward else summaries["discovery"], cases=rows)
    (root / "verified.json").write_text(json.dumps(result, indent=2) + "\n")


def interval(effects):
    values = np.array(effects)
    samples = np.random.default_rng(751207).integers(len(values), size=(10000, len(values)))
    return np.quantile(100*values[samples].mean(1), [.025,.975]).round(2).tolist()


def verify_roster(root, trained):
    lock = json.loads((root / "tape_replication.json").read_text())
    total = 0
    for c in lock["scenes"]:
        for seed in lock["seeds"]:
            folder = root / "native" / f"step9600_seed{seed}"
            treatments = [(m,r) for m in ("turn","direct") for r in ("live","opposite","clean")]
            for tag in ("nominal", "yneg", "ypos"):
                arms = [(m,"live") for m in ("turn","direct")] if tag == "nominal" else treatments+[("turn","at10"),("fixed","live")]
                for mode, arm in arms:
                    name = f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}_{mode}_{arm}.npz"
                    with np.load(folder / name) as trial:
                        assert str(trial["model_sha"]) == lock["weights"][f"{mode}_{seed}"]
                        assert json.loads(str(trial["case"]))["group"] == c["group"]
                        n = int(trial["steps"]); cuts = trial["start"]
                        assert cuts[0] == 0 and n == len(trial["a"])
                        owner = np.searchsorted(cuts, np.arange(n), side="right") - 1
                        age = np.arange(n) - cuts[owner]
                        assert np.array_equal(trial["plans"][owner, age], trial["a"])
                        if mode == "fixed" or arm == "at10":
                            assert np.array_equal(cuts, np.arange(0,n,10))
                        elif arm == "live":
                            record = trained/"runs"/f"{mode}_{seed}"/"step9600.json"
                            threshold = json.loads(record.read_text())["calibration"]["threshold"]
                            elapsed = np.r_[0, age[:-1]+1]
                            fire = (np.arange(n)==0) | (elapsed==20) | ((elapsed>=3)&(elapsed<20)&(trial["scores"]>threshold))
                            assert np.array_equal(cuts, np.flatnonzero(fire))
                    total += 1
    assert total == 1296 == len(list((root/"native").glob("*/*.npz")))


if __name__ == "__main__":
    import sys
    verify(Path(sys.argv[1]))

