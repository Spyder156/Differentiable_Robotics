"""Verify both pixel-to-action archives before releasing the dedicated worker."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np


H = Path("/media/raghav/HardDrive1/ActionTokenisation")
ROOT = H/"overnight_physics/encoder_ablation"
RECEIPT = H/"overnight_physics_workers/vision"


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while block := f.read(2**20):
            h.update(block)
    return h.hexdigest()


def verify():
    if not (ROOT/"motor.complete").is_file() or not (ROOT/"pixel.complete").is_file():
        return False
    if not all((ROOT/f).is_file() for f in ("substep/figure.sha256","motion_readout/local.sha256","camera_precision.complete","substep/precision/verified.sha256","substep/canonical_cadence/verified.sha256","substep/render_scale/verified.sha256","substep/local_map/verified.sha256","substep/second_view/verified.sha256","substep/scale_transfer/verified.sha256","lift_fork/verified.sha256","token_recall/verified_producer.sha256","recovery_credit/verified.json","recovery_replication/verified.json","path_area/verified.json","fixed_cutter/verified.json","modality_fork/verified.json","motor_verification/producer.sha256")):
        return False
    substeps = json.loads((ROOT/"substep/scores.json").read_text())["audits"]
    assert len(substeps) == 16 and all(v["independent_solver_twins"] for v in substeps.values())
    displacement = json.loads((ROOT/"motion_readout/paired_scores.json").read_text())
    assert displacement["unseen_1"]["hand_all"]["tasks"] == 10
    fork = json.loads((ROOT/"lift_fork/scores.json").read_text())
    assert fork["registered_prefixes"] == 180 and fork["exact_prefixes"] > 0
    precision_native = list((ROOT/"camera_precision").glob("*/native/**/*.npz"))
    assert len(precision_native) == 480, len(precision_native)
    result = json.loads((ROOT/"motor_scores.json").read_text())
    assert result["complete"] and result["observed"] == 480 and result["prefix_pairs"] == 240
    initial = [(ROOT/f"{arm}_initial.sha256").read_text() for arm in ("ordered", "static")]
    assert initial[0] == initial[1]
    source = json.loads((ROOT/"pixel_protocol.json").read_text())
    assert digest(ROOT/"triplets.npy") == source["schedule"]
    for arm in ("ordered", "static"):
        a = ROOT/arm
        receipt = json.loads((a/"motor_source.json").read_text())
        assert receipt["encoder"] == digest(ROOT/"weights"/(arm+".pt"))
        assert len(list((a/"native").glob("*.npz"))) == 240
        for lock in (a/"locks").glob("*.json"):
            policy = json.loads(lock.read_text())
            assert policy["checkpoint"] == digest(a/"models"/(lock.stem+".pt"))
    locations = "code inputs weights camera_precision motor actor_runtime ordered/data static/data ordered/models static/models ordered/locks static/locks ordered/native static/native"
    remote = f"cd /workspace/encoder_ablation && find {locations} -type f ! -name '*.pyc' ! -name '*.part' -print0 | sort -z | xargs -0 -r sha256sum"
    sums = subprocess.check_output(["bash","artifacts/dec28/remote.sh","vision",remote], text=True)
    for line in sums.splitlines():
        value, name = line.split("  ", 1)
        local = ROOT/name
        if not local.is_file() or digest(local) != value:
            return False
    assert len(sums.splitlines()) > 3800
    (ROOT/"producer_sha256.txt").write_text(sums)
    (ROOT/"closure.json").write_text(json.dumps(dict(physical_trials=480, precision_crossover_trials=len(precision_native), paired_initials=240, same_lift_continuations=fork["swapped_native"], same_lift_replay_controls=len(fork["source_replay_controls"]), temporal_recall_native=192, matched_remote_digests=len(sums.splitlines()),
        source_training_steps_per_camera=6000, identical_initial_parameters=initial[0].strip(),
        matched_solver_replays=len(substeps), solver_images=sum(v["subframes"] for v in substeps.values()),
        native_prefix_mismatches=len(result["prefix_mismatches"]), utc=time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime())),indent=2))
    subprocess.run(["python","artifacts/dec28/workers.py","retire","vision"],check=True)
    return (RECEIPT/"worker_retired.json").is_file()


if __name__ == "__main__":
    os.environ["AKTOK_WORKER_STUDY"]="overnight_physics"
    while not (RECEIPT/"worker_retired.json").is_file():
        try:
            if verify():
                break
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(str(exc)[:240], flush=True)
        time.sleep(45)

