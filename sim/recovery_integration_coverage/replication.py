"""Repeat all three recovery-teaching fits and paired rollouts using a second training seed."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from score import score
from source import BASE, ENV, HERE, SSH, put, read, sha
from workflow import get_remote, wait


def store(path, data):
    if path.exists():
        assert read(path) == data, path
    else:
        path.write_text(json.dumps(data, indent=2) + "\n")


def main(root):
    primary = root / "coverage"
    dest = root / "coverage_seed22"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(primary / "protocol.json", dest / "protocol.json")
    spec = read(dest / "protocol.json")
    archives = {"original": root / "native/intent/source_teaching.tar",
                "supported": primary / "supported/training.tar", "expanded": primary / "expanded/training.tar"}
    store(dest / "registration.json", {
        "target_registry": sha(dest / "protocol.json"), "training": {k: sha(p) for k, p in archives.items()},
        "seed": 22, "sample_seed": 12866, "starts": 54,
        "plan": "Repeat all three fits with new initialization and minibatch draws, with the original actor, cases and hyperparameters. Measure all four physical futures. Report both seeds and identical-nominal-control checks. Evaluate the original locked timing choices on each new actuator; they receive the unchanged ordinary prefix.",
    })
    train = HERE.parent / "recovery_integration_native/train_intention.py"
    put(train, "study/coverage_seed_train.py")
    weights = {}
    for group, archive in archives.items():
        work = dest / group
        work.mkdir(exist_ok=True)
        remote = "coverage_seed22_" + group
        lock = work / "weights_lock.json"
        if not lock.exists():
            roster = "" if group == "original" else f" --source-roster coverage_{group}.json"
            cmd = f"cd {BASE} && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u study/coverage_seed_train.py . --seed 22 --output {BASE}/{remote}{roster}"
            with archive.open("rb") as inp, (work / "fit.log").open("wb") as log:
                subprocess.run([*SSH, cmd], stdin=inp, stdout=log, stderr=log, check=True)
            for filename in ("option22.pt", "option22.json"):
                get_remote(remote + "/" + filename, work / filename)
            fit = read(work / "option22.json")
            old = root / "native/intent/models" if group == "original" else primary / group
            before = read(old / "option11.json")
            for field in ("steps", "batch", "params", "applied_transitions", "distinct_starts", "success_suffixes"):
                assert fit[field] == before[field], (group, field)
            assert fit["seed"] == 22 and fit["schedule_sha256"] != before["schedule_sha256"]
            assert fit["weights"] == sha(work / "option22.pt") != before["weights"]
            store(lock, dict(weights=fit["weights"], training=sha(archive), parameters=fit["params"],
                             applied_transitions=fit["applied_transitions"]))
        weights["late_" + group] = read(lock)["weights"]
    store(dest / "weights_lock.json", weights)
    put(dest / "weights_lock.json", "coverage_seed22_weights_lock.json")
    put(HERE / "rollout.py", "study/coverage_repeat.py")
    wait(root / "native/native_lane_released.json")
    # Resume whole matched groups, preserving any completed group from a previous invocation.
    if not (dest / "native.complete").exists():
        done = []
        for r in spec["target"]:
            case = r["id"]
            if all((dest / "test" / name / (case + ".npz")).exists() for name in ("features", "carry", *weights)):
                done.append(case)
        resume = dest / "testing_done.txt"
        resume.write_text("\n".join(done))
        put(resume, "coverage_seed22_testing_done.txt")
        command = ENV + "python -u study/coverage_repeat.py --replicate"
        relay = HERE.parent / "recovery_integration_native/relay.py"
        subprocess.run([sys.executable, str(relay), str(root), *SSH, command], check=True)
        (dest / "native.complete").touch()
    score(root, dest)
    ordinary = []
    for row in spec["target"]:
        fname = row["id"] + ".npz"
        with np.load(primary / "test/carry" / fname) as a, np.load(dest / "test/carry" / fname) as b:
            ordinary.append({k: bool(np.array_equal(a[k], b[k])) for k in
                             ("initial", "a", "q", "success", "physics", "front_hash", "wrist_hash")})
    parity = {k: sum(r[k] for r in ordinary) for k in ordinary[0]}
    store(dest / "ordinary_parity.json", dict(n=len(ordinary), identical=parity))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
