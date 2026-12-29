"""Check whether the supplied corrective behavior can complete the fresh tasks from either fork."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from source import ENV, HERE, SSH, put, read, sha
from workflow import wait


def main(root):
    study = root / "coverage"
    dest = root / "coverage_teacher"
    dest.mkdir(exist_ok=True)
    spec = read(study / "protocol.json")
    protocol = dict(parent=sha(study / "protocol.json"), design="Follow up the first training seed's result by supplying the original reference-assisted recovery motor at the exact early and late forks on all 54 starts. Compare full goals and verify whole pre-branch state and applied commands. This is a capability diagnostic designed after the first aggregate score.")
    (dest / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    arrays = {}
    for row in spec["target"]:
        case = row["id"]
        with np.load(study / "test/carry" / (case+".npz")) as carry:
            arrays.update({case+"__"+k:carry[k] for k in ("a","initial","early","late")})
    source = dest / "prefix.npz"
    np.savez_compressed(source, **arrays)
    put(source, "coverage_teacher_prefix.npz")
    put(HERE / "teacher_rollout.py", "study/coverage_teacher.py")
    wait(root / "handoff/live_summary.json")
    if not (dest / "native.complete").exists():
        subprocess.run([sys.executable, str(HERE.parent / "recovery_integration_native/relay.py"), str(root),
                        *SSH, ENV+"python -u study/coverage_teacher.py"], check=True)
        (dest / "native.complete").touch()
    rows = []
    for row in spec["target"]:
        case = row["id"]
        result = dict(id=case)
        group = "familiar" if row["task_name"] in spec["supported"] else "newly_taught" if row["task_name"] in spec["additional"] else "withheld"
        result["group"] = group
        with np.load(study / "test/carry" / (case+".npz")) as carry:
            result["ordinary"] = int(carry["success"])
            for stage in ("early","late"):
                with np.load(dest / stage / (case+".npz")) as branch:
                    fork = int(branch["fork"])
                    assert int(carry[stage]) == fork and str(carry["initial"]) == str(branch["initial"])
                    n = fork if fork>=0 else len(branch["a"])
                    assert np.array_equal(carry["a"][:n], branch["a"][:n]), (case,stage,"a")
                    for k, ref in (("q","q"),("physics","physics"),("front","front_hash"),("wrist_hash","wrist_hash")):
                        assert np.array_equal(branch[k][:n+1],carry[ref][:n+1]), (case,stage,k)
                    result[stage] = int(branch["success"])
        rows.append(result)
    panels = {}
    for group in ("all", "familiar", "newly_taught", "withheld"):
        selected = [r for r in rows if group == "all" or r["group"] == group]
        panels[group] = dict(n=len(selected), **{m:sum(r[m] for r in selected) for m in ("ordinary","early","late")})
    print(panels, flush=True)
    (dest / "summary.json").write_text(json.dumps(dict(panels=panels, rows=rows), indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
