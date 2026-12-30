"""Validate deployed command streams and compare live decisions with reciprocal timing."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, protocol):
    tables = {}
    pairs = {}
    unavailable = []
    for panel in ("final", "stress"):
        for case in protocol[panel]["cases"]:
            runs = {}
            for mode in ("fixed", "turn", "direct", "donor"):
                base = root / "target" / (case["id"] + "_" + mode)
                if mode == "donor":
                    other = root / "target" / (case["donor"] + "_turn.npz")
                    with np.load(other) as z:
                        tape = np.diff(z["starts"])
                    if not len(tape):
                        assert base.with_suffix(".unavailable").read_text() == case["donor"]
                        unavailable.append(case["id"])
                        continue
                with np.load(base.with_suffix(".npz")) as z:
                    a, starts = z["a"], z["starts"]
                    n = int(z["steps"])
                    assert len(a) == n and len(z["q"]) == n+1 and starts[0] == 0
                    owner = np.searchsorted(starts, np.arange(n), side="right") - 1
                    age = np.arange(n) - starts[owner]
                    assert np.array_equal(a, z["plans"][owner, age])
                    intervals = np.diff(starts)
                    assert np.all((intervals >= 3) & (intervals <= 10)) and age[-1] < 10
                    if mode == "fixed":
                        assert np.array_equal(starts, np.arange(0,n,8))
                    elif mode == "donor":
                        assert str(z["donor_sha"]) == digest(other)
                        assert np.array_equal(z["donor_tape"], tape)
                        assert np.array_equal(intervals, np.resize(tape, len(intervals)))
                    else:
                        cutoff = json.loads((root/"thresholds.json").read_text())[mode]["threshold"]
                        since_last = np.r_[0, age[:-1]+1]
                        eligible = (since_last >= 3) & (since_last < 10)
                        score = z["scores"]
                        assert np.array_equal(np.flatnonzero(np.isfinite(score)), np.flatnonzero(eligible))
                        assert np.array_equal(starts,np.flatnonzero((np.arange(n)==0)|(since_last==10)|(eligible&(score>cutoff))))
                    goal = int(z["success"])
                    table = tables.setdefault(panel+"/"+mode, dict(goals=0,n=0,calls=0,steps=0))
                    table["goals"] += goal; table["n"] += 1
                    table["calls"] += len(starts); table["steps"] += n
                    runs[mode] = (goal,starts,a,z["signatures"],tuple(z["initial"]))
            for other in ("fixed","direct","donor"):
                if other not in runs: continue
                g1, s1, a1, o1, i1 = runs["turn"]
                g2, s2, a2, o2, i2 = runs[other]
                assert i1 == i2, case["id"]
                end = min(len(a1),len(a2))
                ticks = (set(s1)^set(s2))
                first = min([end] + [t for t in ticks if t<end])
                cell = pairs.setdefault(panel+"/turn_"+other,dict(n=0,turn_only=0,other_only=0,both=0,neither=0,
                                                                 equal_pre_action=0,equal_pre_sensors=0))
                cell["n"] += 1
                cell[{(1,0):"turn_only",(0,1):"other_only",(1,1):"both",(0,0):"neither"}[g1,g2]] += 1
                cell["equal_pre_action"] += int(np.array_equal(a1[:first],a2[:first]))
                cell["equal_pre_sensors"] += int(np.array_equal(o1[:first+1],o2[:first+1]))
    result = dict(tables=tables,pairs=pairs,unavailable=unavailable)
    (root/"target_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == "__main__":
    import sys
    print(verify(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())))

