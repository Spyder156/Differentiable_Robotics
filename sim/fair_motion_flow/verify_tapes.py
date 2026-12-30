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
    source = root.parent / "anticipation"
    rows = []
    for path in sorted((root / "native").glob("*/*.npz")):
        family = path.parent.name
        with np.load(path) as trial:
            c = json.loads(str(trial["case"]))
            mode, arm = str(trial["mode"]), str(trial["rule"])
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
                assert live["initial"][0] == trial["initial"][0]
                pulse = json.loads(str(trial["movement"]))["first_changed_observation"]
                strict = (np.array_equal(trial["signatures"][:pulse+1], live["signatures"][:pulse+1])
                          and np.array_equal(trial["a"][:pulse], live["a"][:pulse])
                          and np.array_equal(trial["initial"], live["initial"]))
                assert strict == bool(trial["exact_through_pulse"])
                n = min(end, int(live["steps"]))
                ts = np.arange(n)
                diffs = np.flatnonzero(np.isin(ts, cuts) != np.isin(ts, live["start"]))
                rows.append(dict(case=c["id"], suite=c["suite"], task=c["task"], seed=int(family.split("seed")[-1]),
                                 mode=mode, arm=arm, strict=strict, live=int(live["success"]), replay=int(trial["success"]),
                                 live_calls=len(live["start"]), calls=len(cuts), live_steps=int(live["steps"]), steps=end,
                                 support=support, first_change=int(diffs[0]) if len(diffs) else None,
                                 pulse=pulse, replay_ended_in_support=end <= support))
    groups = {}
    for mode in ("turn", "direct"):
        for arm in ("clean", "opposite"):
            subset = [r for r in rows if r["mode"] == mode and r["arm"] == arm]
            counts = Counter((r["suite"], r["task"]) for r in subset)
            assert len(subset) == 72 and set(counts.values()) == {12}
            effects = np.array([np.mean([r["live"]-r["replay"] for r in subset
                                         if (r["suite"], r["task"]) == key]) for key in counts])
            ix = np.random.default_rng(751207).integers(0, len(effects), size=(10000, len(effects)))
            groups[f"{mode}/{arm}"] = dict(n=len(subset), live=sum(r["live"] for r in subset),
                                          replay=sum(r["replay"] for r in subset),
                                          only_live=sum(r["live"] > r["replay"] for r in subset),
                                          only_replay=sum(r["live"] < r["replay"] for r in subset),
                                          strict=sum(r["strict"] for r in subset),
                                          entire_tape_supported=sum(r["replay_ended_in_support"] for r in subset),
                                          interval_pp=np.quantile(100*effects[ix].mean(1), [.025,.975]).round(2).tolist())
    (root / "verified.json").write_text(json.dumps(dict(groups=groups, cases=rows), indent=2) + "\n")


if __name__ == "__main__":
    import sys
    verify(Path(sys.argv[1]))

