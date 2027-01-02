"""At the paid limit, reconcile actual complete records before releasing only idle compute."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from matched_source import expected


STUDY=Path(os.environ.get("AKTOK_ARCHIVE","/media/raghav/HardDrive1/ActionTokenisation"))/"libero_backend_v1/pi"
REMOTE=["bash","sim/libero_backend_v1_pi/host.sh"]


def write(path,obj):
    tmp=path.with_suffix(path.suffix+".pending");tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)


def check(files):
    missing=[]
    for name,expected in files.items():
        p=STUDY/name
        if not p.is_file() or p.stat().st_size!=expected["bytes"]:
            missing.append(name);continue
        h=hashlib.sha256()
        with p.open("rb") as f:
            while part:=f.read(4<<20):h.update(part)
        if h.hexdigest()!=expected["sha256"]:missing.append(name)
    return missing


def stopped():
    return (STUDY/"worker/retired.json").exists()


def main():
    deadline=json.loads((STUDY/"worker/clock.json").read_text())["deadline_epoch"]
    while time.time()<deadline-45*60 and not stopped():time.sleep(15)
    if stopped():return
    # No new productive waves can be accepted. The existing watchdog enforces the same gate.
    subprocess.run(REMOTE+["cd /workspace/libero_backend_v1 && touch stop_new_work"],check=True,timeout=30)
    while time.time()<deadline-8*60 and not stopped():time.sleep(15)
    if stopped():return
    (STUDY/"archive.stop").touch()
    # All raw assets transfers run in bounded blocks; let the final block finish.
    while subprocess.run(["systemctl","--user","is-active","--quiet","aktok-libero-pi-weight-archive.service"]).returncode==0:
        time.sleep(5)
    command=('cd /workspace/libero_backend_v1 && flock -n -x activity/work.lock '
             'bash -c \'if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q "[0-9]"; '
             'then exit 74; fi; python code/close_inventory.py\'')
    # A lost connection is never interpreted as idle. State and the native manifest
    # must be returned by a successful remote lease + actual GPU-process check.
    while not stopped():
        process=subprocess.run(REMOTE+[command],capture_output=True,text=True,timeout=180)
        if process.returncode==0:
            files=json.loads(process.stdout)
            assert "registry/registration.json" in files and "source/verified.json" in files
            break
        time.sleep(12)
    if stopped():return
    write(STUDY/"worker/final_producer.json",files)
    missing=check(files)
    first_check=time.time()
    # Allow the already-running metadata and raw-trace mirrors to finish. On an
    # unrecoverable link the signed remote list retains every missing size and hash.
    while missing and time.time()<max(deadline,first_check+90) and not stopped():
        time.sleep(20)
        missing=check(files)
    if stopped():return
    rows=sum(1 for n in files if n.startswith("native/trials/") and n.endswith(".npz"))
    source=sum(1 for n in files if n.startswith("return_evidence/") and n.endswith(".summary.npz")
                and n.split("/")[1] in ("geometry_return","native_return"))
    audit=STUDY/"primary_verified.json"
    if not missing and rows==720 and expected(STUDY) is not None and source>=expected(STUDY) and not audit.exists():
        subprocess.run([sys.executable,"sim/libero_backend_v1_pi/audit.py",str(STUDY)],check=False)
        subprocess.run([sys.executable,"sim/libero_backend_v1_pi/verify.py",str(STUDY)],check=False)
    training=STUDY/"benchmark/training.archived.json"
    if not training.exists() and not missing:
        subprocess.run([sys.executable,"benchmark/pi05/finish_training.py",str(STUDY),
                        "--allow-unstarted-after-intake"],check=False)
    options={}
    for group,expected in (("timing_trials",80),("confirmation_trials",160),("cost_trials",80)):
        prefix=f"native/{group}/"
        count=sum(name.startswith(prefix) and name.endswith(".npz") for name in files)
        options[group]={"registered_if_admitted":expected,"completed":count,
                        "producer_verifications":[k for k in files if k.startswith(prefix) and k.endswith("/verified.json")]}
    evidence=dict(reason="Paid reservation drained; no active GPU/fit/save when producer manifest was sealed.",
                  checked_epoch=time.time(),deadline_epoch=deadline,files=len(files),missing=missing,
                  actual_primary_held_npz=rows,actual_primary_source_episodes=source,
                  registered_source_count=240,matched_optimizer_source_count=expected(STUDY),
                  complete_primary_verified=audit.exists(),model_training_archived=training.exists(),optional_native=options,producer_sha256=hashlib.sha256((STUDY/"worker/final_producer.json").read_bytes()).hexdigest(),
                  locally_reconstructible=[str(p.relative_to(STUDY)) for p in (STUDY/"outputs").glob("*/step*/hdd_restore.json")])
    write(STUDY/"worker/budget_reconciliation.json",evidence)
    if not missing and audit.exists() and training.exists():
        if not (STUDY/"verified.json").exists():write(STUDY/"verified.json",evidence)
        write(STUDY/"release.json",evidence)
    else:
        write(STUDY/"reconciled_idle_failure.json",evidence)


if __name__=="__main__":main()
