"""Prove all registered records, arm budgets, native initial pairings and local archive bytes."""
import argparse,hashlib,json,time
from collections import Counter
from pathlib import Path
import numpy as np

MARKERS=["fit_lock.json","fork_audit/complete.json","demo_audit/complete.json","optical_windows/complete.json","raw_control_aligned/complete.json","semantic_audit/complete.json","evidence_audit/complete.json","event_timing/complete.json","display/complete.json","pixel_parity.json","product/complete.json","material/audit/complete.json","material/attribution/complete.json","material/confirmation/complete.json","material/display.json","world/independent_forks.npz","event_null/complete.json","recorded_clock/fit_lock.json","recorded_clock/same_weight_clock.json","recorded_clock/fork_audit/complete.json","recorded_clock/demo_audit/complete.json"]
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while v:=f.read(1<<21):h.update(v)
    return h.hexdigest()
def write(p,d):
    tmp=p.with_suffix(".part");tmp.write_text(json.dumps(d,indent=1,allow_nan=False));tmp.replace(p)
def read(p):return json.loads(p.read_text())
def wait(p):
    while not p.exists():time.sleep(10)

def block(base,plan,seed,extra):
    folder=base/f"native_{seed}";goals=0;files=0;same={};hits=Counter()
    for c in plan["cases"]:
        for g,goal in enumerate(c["goals"]):
            goals+=1;key=c["key"]+"_g"+str(g);receipt=[]
            for name in plan["test_arms"]:
                p=folder/f"{key}_{name}.npz";wait(p)
                with np.load(p) as f:
                    assert f["choices"].shape==(4,) and np.array_equal(f["dt"],goal["dt"]) and f["q"].shape==(24,8)
                    assert f["frames"].shape==(4,224,224,3) and np.isfinite(f["q"]).all()
                    fingerprint=(str(f["initial"]),str(f["fork"]),str(f["received_camera"]),str(f["received_goal"]))
                    receipt.append(fingerprint)
                    if name=="replay":
                        assert np.array_equal(f["choices"],goal["actions"])
                        assert np.linalg.norm(f["q"][-1]-f["target_q"])<1e-5
                    if name=="hold":assert (f["choices"]==0).all()
                hits[name]+=1;files+=1
            assert len(set(receipt))==1
            if key in extra:assert extra[key]==receipt[0],("paired source mismatch",key)
            same[key]=receipt[0]
    # Previously registered unrelated later stages are stored only in their own native folders.
    assert len(list(folder.glob("*.npz")))==files
    return dict(physical_goals=goals,rollouts=files,arms=dict(hits),four_calls_and_24_controls=True),same

def produce(root):
    r=root/"results";archive=r/"archive_checksums.json"
    for name in MARKERS:wait(r/name)
    for field in ("servo","material/native","material/forced_field","world","recorded_clock/servo"):
        for j in (0,1):wait(r/field/"native_11"/f"shard_{j}.json")
    for seed in (22,33):
        for j in (0,1):wait(r/"servo"/f"native_{seed}"/f"shard_{j}.json")
    audit={};shared={}
    for lane in ("servo","material/native","material/forced_field","world","recorded_clock/servo"):
        base=r/lane;plan=read(base/"protocol.json");a,keys=block(base,plan,11,shared if lane=="material/forced_field" else {})
        audit[lane]=a
        if lane in ("servo","material/native"):shared.update(keys)
    plan=read(r/"servo/replication_protocol.json")
    for seed in (22,33):
        a,keys=block(r/"servo",plan,seed,shared);audit["replication"+str(seed)]=a
    source=read(r/"source_lock.json")
    unique=dict(material=len(list((root/"material_data").glob("*.npz"))),combined_forks=len(list((root/"product_data").glob("*.npz"))),confirmation=len(list((root/"material_confirmation/material_data").glob("*.npz"))))
    assert unique==dict(material=240,combined_forks=48,confirmation=52)
    code={p.name:sha(p) for p in sorted((root/"code").glob("*.py"))}
    write(r/"verification.json",dict(native=audit,total_completed_native_rollouts=sum(v["rollouts"] for v in audit.values()),new_capture_files=unique,source_episodes={k:len(v) for k,v in source["train"].items()},code=code,checks="Four decisions / 24 real controls; independent fresh starts, pixel and goal frame SHA equal across arms and replication seeds; each reference exactly reaches its measured target."))
    files={}
    for name,folder in (("results",r),("material_data",root/"material_data"),("product_data",root/"product_data"),("material_confirmation_data",root/"material_confirmation/material_data")):
        for p in sorted(folder.rglob("*")):
            if p.is_symlink() or not p.is_file() or p==archive or p.suffix not in (".json",".pt",".npz"):continue
            files[name+"/"+str(p.relative_to(folder))]=dict(bytes=p.stat().st_size,sha=sha(p))
    write(archive,dict(artifacts=files,total_bytes=sum(v["bytes"] for v in files.values()),timing=time.time()))
def verify(root):
    r=root/"results";manifest=read(r/"archive_checksums.json");fail=[]
    for key,v in manifest["artifacts"].items():
        p=root/key
        if not p.is_file() or p.stat().st_size!=v["bytes"] or sha(p)!=v["sha"]:fail.append(key)
    if fail:raise ValueError(("Missing or mismatched archive bytes",fail))
    write(root/"archive_verification.json",dict(files=len(manifest["artifacts"]),bytes=manifest["total_bytes"],digest=sha(r/"archive_checksums.json"),time=time.time(),native=read(r/"verification.json")["native"],verified=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["produce","verify"]);a=p.parse_args();(produce if a.mode=="produce" else verify)(a.root)
