"""Verify the three remaining ordinary π0.5 cohorts and release the dedicated worker early."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from budget_close import REMOTE, STUDY, check, stopped, write
from raster_audit import audit_record
from gallery import render


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        h=hashlib.sha256()
        while b:=stream.read(4<<20):
            h.update(b)
        return h.hexdigest()


def summaries():
    protocol=read(STUDY/"baseline_only.json")
    registry=STUDY.parent/"registry"
    assert sha(registry/"registration.json")==protocol["registry_sha256"]
    assert sha(registry/"held.json")==read(registry/"registration.json")["files"]["held.json"]
    cases={c["id"]:c for c in read(registry/"held.json")["cases"]}
    assert len(cases)==80
    table=STUDY/"held.csv"
    if not table.exists():
        return
    with table.open() as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        rows={(int(r["step"]),r["case_id"]):r for r in reader if r["arm"]=="native"}
    stages=[]
    for step in protocol["steps"]:
        stage=f"step{step:06d}"
        folder=STUDY/"native/trials/native"/stage
        verified=folder/"verified.json"
        incomplete=folder/"incomplete.json"
        if not verified.is_file() and not incomplete.is_file():
            return
        source=verified if verified.exists() else incomplete
        receipt=read(source)
        excluded=receipt.get("withheld",{})
        assert set(receipt["files"]).isdisjoint(excluded)
        assert set(receipt["files"])|set(excluded)==set(cases)
        if any((step,case) not in rows for case in receipt["files"]):
            return
        fit=STUDY/"outputs/stock"/stage
        restored=fit/"hdd_restore.json"
        if not restored.is_file():
            return
        package=STUDY/"outputs/native"/stage/"receipt.json"
        model=read(package)
        assert model["arm"]=="native" and model["step"]==step and model["seed"]==11
        assert model["registration"]==protocol["registry_sha256"]
        assert read(restored)["receipt_sha256"]==model["base_receipt_sha256"]==sha(fit/"receipt.json")
        assert sha(package)==receipt["checkpoint_sha256"]
        stages.append((step,folder,receipt,excluded,fit,source,package))
    physical={};delivered={};out=[];seen_raw=[]
    for step,folder,seal,excluded,fit,source,package in stages:
        n=solves=calls=controls=0
        warm_times=[];queued_times=[];first_time=None;time_wall=0.
        suites={c["suite"]:{"scored":0,"solves":0} for c in cases.values()}
        draws={};changed=0;maxpixel=0
        for cid,case in cases.items():
            if cid in excluded:
                e=excluded[cid]
                assert e["policy_actions"]==0 and e["policy_queries"]==0
                assert sha(STUDY/e["source"])==e["sha256"]
                continue
            row=rows[step,cid]
            n+=1
            path=folder/(cid+".npz")
            record=read(path.with_suffix(".json"))
            assert row["raw_sha256"]==seal["files"][cid]==sha(path)==record["raw_sha256"]
            assert row["checkpoint_sha256"]==record["checkpoint_sha256"]==sha(package)
            m=record["reset_metrics"]
            phy=tuple(m[k] for k in ("physics","q","texture","rgba","mjcf","official_init"))
            obs=tuple(m["delivered_cameras"])
            assert physical.setdefault(cid,phy)==phy and delivered.setdefault(cid,obs)==obs
            assert m["matched_initial_sha256"]==row["initial_sha256"]==record["initial_sha256"]
            assert max(m["pixel_max"])<=1
            number=audit_record(STUDY/"native/scenes_v2"/cid,m)
            draws[number]=draws.get(number,0)+1
            maxpixel=max(maxpixel,max(m["pixel_max"]))
            changed+=int(m["raw_cameras"]!=m["delivered_cameras"])
            with np.load(path,allow_pickle=False) as d:
                assert json.loads(str(d["case"]))==case
                assert str(d["checkpoint_sha256"])==row["checkpoint_sha256"] and d["initial"][0]==row["initial_sha256"]
                assert tuple(d["initial"][1:3])==obs and d["initial"][3]==phy[1]
                success=int(d["goal"])
                steps=len(d["a"]);plan=d["launch_tick"]
                assert success==int(d["flags"].all())==int(row["success"])==record["success"]
                assert success or steps==case["horizon"]
                np.testing.assert_array_equal(plan,np.arange(0,steps,5))
                np.testing.assert_array_equal(d["age"],np.arange(steps)%5)
                np.testing.assert_array_equal(d["requested"],d["plans"][np.arange(steps)//5,d["age"]])
                np.testing.assert_array_equal(d["a"],np.clip(d["requested"],-1,1))
                assert len(plan)==int(row["plans"]) and steps==int(row["control_steps"])
                if step==2048 and cid=="spatial_t00_i17":
                    photo=STUDY/"native/gallery/native"/(cid+".npz")
                    assert record["gallery_sha256"]==sha(photo)
                    with np.load(photo,allow_pickle=False) as g:
                        assert str(g["raw_sha256"])==row["raw_sha256"] and g["rgb"].shape[1:]==(2,256,256,3)
                        np.testing.assert_array_equal(g["ticks"],np.r_[np.arange(0,steps,5),steps])
                if first_time is None:
                    first_time=float(d["time_s"][0])
                    warm_times.extend(d["time_s"][plan[1:]].tolist())
                else:
                    warm_times.extend(d["time_s"][plan].tolist())
                queued_times.extend(d["time_s"][d["age"]!=0].tolist())
                solves+=success;calls+=len(plan);controls+=steps;time_wall+=record["elapsed_s"]
                suites[case["suite"]]["scored"]+=1;suites[case["suite"]]["solves"]+=success
            seen_raw.append(row)
        out.append(dict(arm="native",step=step,seed=11,registered=80,trials=n,withheld=excluded,
                        successes=solves,suites=suites,control_steps=controls,plans=calls,episode_wall_seconds=time_wall,
                        training_device_hours=read(package)["training_device_hours"],
                        first_materialized_action_seconds=first_time,
                        median_warm_query_seconds=statistics.median(warm_times),median_queued_seconds=statistics.median(queued_times),
                        original_camera_raw_pairs_different_from_delivered=changed,max_raw_intensity_delta=maxpixel,
                        qualified_reset_attempt_counts=draws,physical_receipt_sha256=sha(source),
                        checkpoint_sha256=sha(package),restored_full_tensor_receipt_sha256=sha(fit/"hdd_restore.json")))
    out_table=STUDY/"baseline_held.csv"
    tmp=out_table.with_suffix(".partial")
    with tmp.open("w") as stream:
        w=csv.DictWriter(stream,fieldnames=columns)
        w.writeheader();w.writerows(seen_raw)
    tmp.replace(out_table)
    return dict(registered=240,scored=len(seen_raw),arm="native",source_budgets=protocol["steps"],
                seed=11,registered_layouts=[17,43],common_physics_and_delivered_first_stereo=True,
                sha256_registry=protocol["registry_sha256"],csv_sha256=sha(out_table),stages=out,
                scope="Ordinary full-size from-random baseline. Previously collected treatment observations are preserved separately.")


def main():
    deadline=read(STUDY/"worker/clock.json")["deadline_epoch"]
    while not stopped() and time.time()<deadline-8*60:
        science=summaries()
        if science:
            break
        time.sleep(25)
    else:
        return
    if not any("spatial_t00_i17" in s["withheld"] for s in science["stages"] if s["step"]==2048):
        gallery=render(STUDY)
        science["native_gallery"]={"file":str(gallery.relative_to(STUDY)),"sha256":sha(gallery)}
    write(STUDY/"baseline_verified.json",science)
    (STUDY/"archive.stop").touch()
    while subprocess.run(["systemctl","--user","is-active","--quiet","aktok-libero-pi-weight-archive"]).returncode==0:
        time.sleep(4)
    command=("cd /workspace/libero_backend_v1 && touch stop_new_work && flock -n -x activity/work.lock "
             "bash -c 'if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q \"[0-9]\"; "
             "then exit 74; fi; python code/close_inventory.py'")
    while not stopped() and time.time()<deadline-8*60:
        proc=subprocess.run(REMOTE+[command],capture_output=True,text=True,timeout=180)
        if proc.returncode:
            time.sleep(12);continue
        manifest=json.loads(proc.stdout)
        assert "native/baseline_only.json" in manifest and "source/verified.json" in manifest
        missing=check(manifest)
        if missing:
            write(STUDY/"worker/baseline_archive_pending.json",dict(missing=missing,epoch=time.time()))
            time.sleep(15);continue
        write(STUDY/"worker/final_producer.json",manifest)
        report=dict(baseline=sha(STUDY/"baseline_verified.json"),registered=240,completed=science["scored"],
                    producer_records=len(manifest),producer_sha256=sha(STUDY/"worker/final_producer.json"),
                    scope_sha256=sha(STUDY/"baseline_only.json"),cloud_idle=True)
        write(STUDY/"verified.json",report);write(STUDY/"release.json",report);return


if __name__=="__main__":
    main()
