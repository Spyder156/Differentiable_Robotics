"""Release the sole benchmark GPU once its native evidence and trained motors are on HDD."""
import hashlib
import json
import subprocess
import time

from budget_close import REMOTE, STUDY, check, stopped, write
from weights import snapshot_receipts
from raster_audit import summarize
from matched_source import expected


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_inventory():
    primary = STUDY / "primary_verified.json"
    training = STUDY / "benchmark/training.archived.json"
    timing = STUDY / "native/timing_trials/hdd_verified.json"
    gallery = STUDY / "native/gallery/index.html"
    required = [primary, training, timing, gallery]
    if not all(p.is_file() for p in required):
        return
    core = read(primary)
    sources = read(training)
    assert (core["trials"], core["case_count"], core["registered_source"]) == (720, 80, 240)
    assert core["source_trials"] == sources["primary_source_episodes"] == expected(STUDY)
    assert sources["primary_packages"] == 9 and sources["no_remaining_source_compute"]
    extras = {"timing_trials": read(timing)["trajectories"]}
    assert extras["timing_trials"] == 80
    for arm, name, count in (("geometry_attention", "confirmation_trials", 160),
                             ("native_cost_return", "cost_trials", 80)):
        status = sources["supplemental_source_status"][arm]
        if status != "admitted":
            assert status in ("declined_by_measured_capacity", "prerequisite_not_admitted",
                              "unstarted_at_intake_cutoff")
            extras[name] = 0
            continue
        receipt = STUDY / "native" / name / "hdd_verified.json"
        if not receipt.exists():
            return
        assert read(receipt)["trajectories"] == count
        extras[name] = count
        required.append(receipt)
    expected = {row["base_sha"] for row in sources["packages"]}
    restores = {}
    for _, receipt in snapshot_receipts():
        marker = receipt.parent / "hdd_restore.json"
        if not marker.exists():
            return
        restored = read(marker)
        key = sha(receipt)
        assert restored["receipt_sha256"] == key and restored["leaf_count"] > 0
        restores[key] = str(marker.relative_to(STUDY))
        required.append(marker)
    assert set(restores) == expected
    raster = summarize(STUDY)
    assert raster["trials"]["records"] == 720
    assert raster["source"]["records"] >= sources["total_verified_source_episodes"]
    required.append(STUDY / "native/raster_audit.json")
    return dict(actual_primary_held=720, actual_source=sources["total_verified_source_episodes"],
                optional_held=extras, source_disposition=sources["supplemental_source_status"],
                complete_weight_restores=restores,
                evidence={str(p.relative_to(STUDY)): sha(p) for p in required})


def main():
    deadline = read(STUDY / "worker/clock.json")["deadline_epoch"]
    while not stopped() and time.time() < deadline - 8 * 60:
        local = local_inventory()
        if local:
            break
        time.sleep(30)
    else:
        return
    # The final leaf and its local reconstruction must finish before this point.
    (STUDY / "archive.stop").touch()
    for _ in range(90):
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                           "aktok-libero-pi-weight-archive.service"]).returncode:
            break
        time.sleep(2)
    else:
        return
    # New work cannot race the final scan: every admitted native, model and source
    # treatment has its producer receipt, and entry through job.sh is now closed.
    command = ("cd /workspace/libero_backend_v1 && touch stop_new_work && "
               "flock -n -x activity/work.lock bash -c "
               "'if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits "
               "| grep -q \"[0-9]\"; then exit 74; fi; python code/close_inventory.py'")
    while not stopped() and time.time() < deadline - 8 * 60:
        proc = subprocess.run(REMOTE + [command], capture_output=True, text=True, timeout=180)
        if proc.returncode:
            time.sleep(15)
            continue
        files = json.loads(proc.stdout)
        assert "registry/registration.json" in files and "source/verified.json" in files
        missing = check(files)
        if missing:
            write(STUDY / "worker/early_archive_pending.json", {"missing": missing, "epoch": time.time()})
            time.sleep(30)
            continue
        inventory = STUDY / "worker/final_producer.json"
        write(inventory, files)
        local.update(epoch=time.time(), producer_sha256=sha(inventory),
                     producer_files_verified=len(files), all_reported_files_on_HDD=True)
        write(STUDY / "verified.json", local)
        write(STUDY / "release.json", local)
        return


if __name__ == "__main__":
    main()
