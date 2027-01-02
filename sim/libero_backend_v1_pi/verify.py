"""Independently verify the nine trained package, trajectory and source-return chains."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from matched_source import ids, expected


ARMS = ("native","native_return","geometry_return")
STEPS = (128,512,2048)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        while part:=stream.read(4<<20):
            h.update(part)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def verify_geometry(path, raw, case, checkpoint):
    with np.load(path, allow_pickle=False) as g:
        assert json.loads(str(g["case"])) == case and str(g["checkpoint_sha256"]) == checkpoint
        assert sha(path.parent / "instrumentation_parity.json") == str(g["parity_sha256"])
        np.testing.assert_array_equal(g["open_tick"], raw["launch_tick"])
        ticks = np.flatnonzero(np.isfinite(raw["uniform_draw"]))
        np.testing.assert_array_equal(g["decision_tick"], ticks)
        np.testing.assert_array_equal(g["uniform"], raw["uniform_draw"][ticks])
        np.testing.assert_array_equal(g["probability"], raw["open_probability"][ticks].astype(np.float32))
        np.testing.assert_array_equal(g["score"], raw["score"][ticks].astype(np.float32))
        np.testing.assert_array_equal(g["elective_open"], np.isin(ticks, raw["launch_tick"]))
        past = np.searchsorted(raw["launch_tick"], ticks, side="left") - 1
        assert (past >= 0).all()
        np.testing.assert_array_equal(g["active_open_tick"], raw["launch_tick"][past])
        assert g["prefix"].shape == (len(raw["launch_tick"]), 2048)
        if bool(g["exact_tap_qualified"]):
            assert g["signed_turn"].shape == (len(ticks), 2048)
            assert g["mixed_path"].shape == (len(ticks), 3, 2048)
        else:
            assert g["raw_clock_path"].shape == (len(ticks), 3, 2048)


def verify(root):
    source_seal = root.parent/"registry/registration.json"
    registry_sha = sha(source_seal)
    manifest = load(source_seal)
    for file, expected in manifest["files"].items():
        assert sha(source_seal.parent/file) == expected
    cases = {r["id"]:r for r in load(source_seal.parent/"held.json")["cases"]}
    plans = load(root/"return_evidence/source_plan.json")
    reference = {}
    initial_all = {}
    actual_stereo = {}
    physical = {}
    source_registry = {}
    results = []
    source_rows = []
    csv_path = root/"held.csv"
    with csv_path.open() as stream:
        heldrows = {(r["arm"],int(r["step"]),r["case_id"]):r for r in csv.DictReader(stream)}
    assert len(cases)==80 and len(heldrows)==720
    for step in STEPS:
        for arm in ARMS:
            subgroup = f"step{step:06d}"
            saved = root/"outputs"/arm/subgroup
            r = load(saved/"receipt.json")
            assert (r["arm"],r["step"],r["seed"],r["registration"]) == (arm,step,11,registry_sha)
            assert r["base_receipt_sha256"] == sha(root/r["base"]/"receipt.json")
            if arm != "native":
                assert sha(saved/"law.npz")==r["law_file_sha256"]
                source = root/"return_evidence"/arm/subgroup
                assert sha(source/"verified.json")==r["source_return_receipt_sha256"]
                for b, group in enumerate(plans[str(step)]):
                    assert len(group)==20
                    accepted = ids(root, step, b, require_release=True)
                    assert accepted is not None
                    update = load(source/"verified.json")["updates"][b]
                    assert update["source_cases"] == accepted
                    for case in (c for c in group if c["id"] in accepted):
                        path=source/f"batch{b}"/(case["id"]+".json")
                        item=load(path)
                        assert item["case"]==case and case["layout"] in (3,13,23,33)
                        assert item["model"]==r["base_receipt_sha256"]
                        assert sha(path.with_suffix(".npz"))==item["raw_sha256"]
                        assert sha(path.with_suffix(".summary.npz"))==item["compact_sha256"]
                        assert bool(all(item["official_flags"]))==item["goal"]
                        source_key=(step,case["id"])
                        assert source_registry.setdefault(source_key,item["initial"])==item["initial"]
                        source_rows.append(dict(arm=arm, step=step, case_id=case["id"],
                                                success=int(item["goal"]), raw_sha256=item["raw_sha256"]))
            folder=root/"native/trials"/arm/subgroup
            seal=load(folder/"verified.json")
            assert set(seal["files"])==set(cases) and seal["registry_sha256"]==registry_sha
            assert seal["checkpoint_sha256"]==sha(saved/"receipt.json")
            goals,controls,calls=0,0,0
            query_times=[];queued_times=[];first_query=None;case_wall=0
            raw_scatter=0; raw224=0; raw56=0; changed_pixels=0; largest_pixel_delta=0
            for cid, case in cases.items():
                path=folder/(cid+".npz")
                receipt=load(path.with_suffix(".json"))
                row=heldrows[arm,step,cid]
                assert receipt["raw_sha256"]==sha(path)==seal["files"][cid]==row["raw_sha256"]
                traced = (step == 2048 and arm == "geometry_return" and
                          cid in ("spatial_t00_i17", "spatial_t00_i43"))
                if traced:
                    geometry = root / "native/gallery" / arm / (cid + ".geometry.npz")
                    assert sha(geometry) == receipt["geometry_sha256"]
                if step == 2048 and (cid == "spatial_t00_i17" or traced):
                    capture=root/"native/gallery"/arm/(cid+".npz")
                    assert sha(capture)==receipt["gallery_sha256"]
                    with np.load(capture,allow_pickle=False) as scene:
                        assert scene["rgb"].shape[1:]==(2,256,256,3)
                        assert str(scene["raw_sha256"])==receipt["raw_sha256"]
                        assert np.array_equal(scene["ticks"],np.r_[np.arange(0,int(row["control_steps"]),5),int(row["control_steps"])])
                with np.load(path,allow_pickle=False) as raw:
                    if traced:
                        verify_geometry(geometry, raw, case, receipt["checkpoint_sha256"])
                    assert json.loads(str(raw["case"]))==case
                    assert str(raw["checkpoint_sha256"])==r_sha(receipt,row,seal)
                    key=tuple(raw["initial"].tolist())
                    assert key[0]==receipt["initial_sha256"]==row["initial_sha256"]
                    assert reference.setdefault(cid,key[0])==key[0], f"Native reset differs on {arm}/{step}/{cid}"
                    initial_all.setdefault(cid,set()).add(key)
                    diagnostics=receipt["reset_metrics"]
                    state=tuple(diagnostics[x] for x in ("physics","official_init","mjcf","texture","rgba","q"))
                    assert physical.setdefault(cid,state)==state
                    assert diagnostics["matched_initial_sha256"]==key[0]
                    assert tuple(diagnostics["delivered_cameras"])==key[1:3]
                    assert diagnostics["q"]==key[3]
                    assert max(diagnostics["pixel_max"])<=1
                    actual_stereo.setdefault(cid,set()).add(tuple(diagnostics["raw_cameras"]))
                    raw_scatter+=int(diagnostics["raw_cameras"]!=diagnostics["delivered_cameras"])
                    raw224+=int(diagnostics["raw_224"]!=diagnostics["delivered_224"])
                    raw56+=int(diagnostics["raw_56"]!=diagnostics["delivered_56"])
                    changed_pixels+=sum(diagnostics["differing_pixels"])
                    largest_pixel_delta=max(largest_pixel_delta,*diagnostics["pixel_max"])
                    n=len(raw["a"]); opening=raw["launch_tick"]
                    assert int(raw["goal"])==int(row["success"])==int(raw["flags"].all())
                    assert int(raw["goal"]) or n==case["horizon"]
                    assert len(opening)==receipt["plans"] and n==receipt["control_steps"]
                    np.testing.assert_array_equal(raw["a"],np.clip(raw["requested"],-1,1))
                    plan_index=np.searchsorted(opening,np.arange(n),side="right")-1
                    age=np.arange(n)-opening[plan_index]
                    np.testing.assert_array_equal(age,raw["age"])
                    np.testing.assert_array_equal(raw["requested"],raw["plans"][plan_index,age])
                    for t in range(0,n-9,10):
                        active=opening[(opening>=t)&(opening<t+10)]-t
                        assert len(active)==2 and active[0]==0 and 2<=active[1]<=8
                        if arm!="geometry_return":assert active[1]==5
                    # Exclude the first actual query from the first case for a distinct warm timing.
                    times=raw["time_s"]
                    launch_mask=np.zeros(n,bool); launch_mask[opening]=True
                    if first_query is None:
                        first_query=float(times[0]); warm_open=opening[1:]
                    else:
                        warm_open=opening
                    query_times.extend(times[warm_open].tolist())
                    queued_times.extend(times[~launch_mask].tolist())
                    goals+=int(raw["goal"]);controls+=n;calls+=len(opening);case_wall+=receipt["elapsed_s"]
            results.append(dict(arm=arm,step=step,trials=len(cases),solves=goals,
                                control_steps=controls,plans=calls,first_materialized_action_seconds=first_query,
                                median_warm_query_seconds=median(query_times),median_queue_tick_seconds=median(queued_times),
                                episode_wall_seconds=case_wall,weight_receipt_sha256=sha(saved/"receipt.json"),
                                actual_renders_different_from_shared_at_reset=raw_scatter,
                                actual_224_input_difference=raw224,actual_56_input_difference=raw56,
                                total_changed_stereo_pixels=changed_pixels,max_raw_channel_delta=largest_pixel_delta))
    assert len(source_rows) == expected(root)
    assert len(source_registry)*2 == len(source_rows)
    result=dict(trials=len(heldrows),case_count=len(cases),registered_source=240,source_trials=len(source_rows),native=results,
                source=source_rows,delivered_stereo_reset_hashes_identical=sum(len(v)==1 for v in initial_all.values()),
                actual_stereo_reset_hashes_identical=sum(len(v)==1 for v in actual_stereo.values()),
                all_physical_fingerprints_identical=True,held_csv_sha256=sha(csv_path),registry_sha256=registry_sha)
    out=root/"primary_verified.json"
    tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2));tmp.replace(out)


def r_sha(receipt,row,seal):
    value=receipt["checkpoint_sha256"]
    assert value==row["checkpoint_sha256"]==seal["checkpoint_sha256"]
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    verify(parser.parse_args().root)
