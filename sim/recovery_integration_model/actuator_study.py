"""Bounded, resumable native collection, followed by separate source and target locks."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

from drive import CODE,LOCAL,REMOTE,WORK,grab,json_file,put,remote
from prepare import digest


HERE=LOCAL/"same_actuator"
REMOTE_ROOT=WORK+"/same_actuator"
NATIVE_CODE=CODE.parent/"recovery_integration_native"
SIM="/tmp/aktok_recovery_integration"
SNAPSHOT=REMOTE_ROOT+"/native_base"


def stage(camera):
    if not camera:raise ValueError("Supply the exact verified native camera checkpoint path on A.")
    remote(f"mkdir -p {REMOTE_ROOT}")
    for fname in ("protocol.json",):
        put(HERE/fname,"same_actuator/"+fname)
    # The small file is our own trained parameter snapshot, already produced on this original pod.
    put(LOCAL/"models/corrected_11.pt","same_actuator/corrected.pt")
    for name in ("actuator_collect.py","actuator_fit.py"):
        put(CODE/name,"same_actuator/"+name)
    remote(f"test -s {shlex.quote(camera)} && test -s {SIM}/study/live.py && sha256sum {REMOTE_ROOT}/corrected.pt")
    json_file(HERE/"runtime.json",dict(camera=camera,source={name:digest(CODE/name)for name in
                 ("actuator_collect.py","actuator_fit.py","gate.py","collect_features.py","stream_clock.py")},
                 native={name:digest(NATIVE_CODE/name)for name in ("driver.py","live.py","environment.py","stream.py")},
                 model=digest(LOCAL/"models/corrected_11.pt"),protocol=digest(HERE/"protocol.json")))
    freeze_runtime()


def freeze_runtime():
    runtime=json.loads((HERE/"runtime.json").read_text())
    remote(f"mkdir -p {SNAPSHOT}/study && ln -sfn {SIM}/actor {SNAPSHOT}/actor && ln -sfn {SIM}/inputs {SNAPSHOT}/inputs && ln -sfn {SIM}/reference {SNAPSHOT}/reference")
    native=dict(runtime["native"],**{"design.py":digest(NATIVE_CODE/"design.py")})
    for name,expected in native.items():
        assert expected==digest(NATIVE_CODE/name)
        put(NATIVE_CODE/name,"same_actuator/native_base/study/"+name)
        actual=remote(f"sha256sum {SNAPSHOT}/study/{name}",capture_output=True,text=True).stdout.split()[0]
        assert actual==expected
    json_file(HERE/"native_snapshot.json",native)


def preflight_controls():
    assert not (HERE/"started.json").exists()
    old=digest(HERE/"runtime.json")
    hashes={}
    for name in ("actuator_collect.py","actuator_fit.py"):
        put(CODE/name,"same_actuator/"+name)
        expected=digest(CODE/name)
        assert remote(f"sha256sum {REMOTE_ROOT}/{name}",capture_output=True,text=True).stdout.split()[0]==expected
        hashes[name]=expected
    content=json.loads((CODE/"actuator_controls.json").read_text())
    json_file(HERE/"controls_protocol.json",content)
    json_file(HERE/"controls_runtime.json",dict(previous_runtime=old,code=hashes,controls_protocol=digest(HERE/"controls_protocol.json")))


def collect(split,width):
    r=json.loads((HERE/"runtime.json").read_text())
    done=HERE/"completed_names.txt"
    names=sorted(str(p.relative_to(HERE))for p in (HERE/split/"sealed").glob("*.npz"))
    done.write_text("\n".join(names)+"\n");put(done,"same_actuator/completed_names.txt")
    assert (HERE/"native_snapshot.json").exists()
    env=dict(RECOVERY_INTEGRATION=SNAPSHOT,INERTIA_V1C=r["camera"],OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",PYTHONPATH=f"{WORK}/code:{SNAPSHOT}/study")
    cmd=" ".join(f"{key}={shlex.quote(value)}"for key,value in env.items())
    run=f"cd {SIM} && flock {REMOTE_ROOT}/study.mutex env {cmd} python -Bu {REMOTE_ROOT}/actuator_collect.py {REMOTE_ROOT} {split} {width}"
    subprocess.run([sys.executable,str(NATIVE_CODE/"relay.py"),str(HERE),*REMOTE,run],check=True)


def pack(split):
    spec=json.loads((HERE/"protocol.json").read_text())
    rows=[r for r in spec["rows"]if r["split"]==split];ids=[r["id"]for r in rows]
    assembled={};source_hash={}
    for uid in ids:
        path=HERE/split/"sensor"/(uid+".npz");source_hash[uid]=digest(path)
        with np.load(path)as f:
            assert str(f["id"])==uid
            for k in ("emission","transfer_emission","queue","age","available","times","language","normal_launches","native_controls"):
                assembled.setdefault(k,[]).append(f[k])
    suffix="source" if split=="calibration"else "test"
    dest=HERE/(suffix+"_features.npz")
    np.savez_compressed(dest,ids=ids,**{k:np.stack(v)for k,v in assembled.items()})
    json_file(HERE/(suffix+"_sensor_hashes.json"),source_hash);put(dest,"same_actuator/"+dest.name)
    return ids


def pair_payoffs(split,ids):
    payoffs={};audits={}
    for uid in ids:
        base=HERE/split/"sealed"
        with np.load(base/(uid+"_fixed.npz"))as f:
            payoffs[uid]={"carry":int(f["success"])};audits[uid]={}
            for policy,action in (("always_early","early_refresh"),("always_late","late_refresh")):
                with np.load(base/(uid+"_"+policy+".npz"))as b:
                    assert int(f["steps"])==len(f["a"]) and int(b["steps"])==len(b["a"])
                    trigger=int(b["fork"]);ct=trigger if trigger>=0 else min(len(f["a"]),len(b["a"]))
                    same_init=str(f["initial"])==str(b["initial"])
                    diffs={k:int(np.sum(f[k][:ct+1]!=b[k][:ct+1]))for k in ("front_hash","wrist_hash","physics","q_hash")}
                    actions_equal=bool(np.array_equal(f["a"][:ct],b["a"][:ct]))
                    assert same_init and actions_equal and all(diffs[k]==0 for k in ("front_hash","physics","q_hash")),(uid,action,diffs)
                    assert len(b["launch"])==int(np.ceil(len(b["a"])/10))+(trigger>=0)
                    payoffs[uid][action]=int(b["success"]);audits[uid][action]=dict(observed=ct,initial=same_init,matching_commands=actions_equal,mismatches=diffs)
    json_file(HERE/split/"pair_integrity.json",audits)
    return payoffs


def fit():
    ids=pack("calibration");assert len(ids)==60
    rewards=pair_payoffs("calibration",ids)
    src=HERE/"source_manifest.json";json_file(src,dict(returns=rewards,actor_sha=digest(LOCAL/"models/corrected_11.pt")))
    put(src,"same_actuator/source_manifest.json")
    remote(f"cd {REMOTE_ROOT} && PYTHONPATH={WORK}/code python -Bu actuator_fit.py fit {REMOTE_ROOT}")
    ck=grab("same_actuator/gates.pt",HERE/"gates.pt");info=grab("same_actuator/gate_audit.json",HERE/"gate_audit.json")
    json_file(HERE/"weights_lock.json",dict(weights_sha256=ck,audit_sha256=info,source=digest(src),
              source_features=digest(HERE/"source_features.npz"),registration=digest(HERE/"protocol.json")))


def lock():
    assert (HERE/"weights_lock.json").exists()
    ids=pack("test");assert len(ids)==45
    remote(f"cd {REMOTE_ROOT} && PYTHONPATH={WORK}/code python -Bu actuator_fit.py predict {REMOTE_ROOT}")
    sha=grab("same_actuator/decisions.json",HERE/"decisions.json")
    rows=json.loads((HERE/"decisions.json").read_text())["rows"]
    assert ids==[r["id"]for r in rows]
    json_file(HERE/"decision_lock.json",dict(decisions_sha256=sha,weights=digest(HERE/"weights_lock.json"),
              source="60 physically measured same-actor triples",test_features=digest(HERE/"test_features.npz"),test_cases=45))


def score():
    lock=json.loads((HERE/"decision_lock.json").read_text());assert lock["decisions_sha256"]==digest(HERE/"decisions.json")
    rows=json.loads((HERE/"decisions.json").read_text())["rows"];ids=[r["id"]for r in rows]
    goals=pair_payoffs("test",ids)
    spec=json.loads((HERE/"protocol.json").read_text());meta={r["id"]:r for r in spec["rows"]if r["split"]=="test"}
    cases={r["id"]:r for r in rows};names=list(rows[0]["methods"])+["fixed","always_early","always_late","hindsight"]
    mapping={"fixed":"carry","always_early":"early_refresh","always_late":"late_refresh"}
    rec=[]
    for uid in ids:
        per={}
        for name in names:
            if name=="hindsight":
                choice=max(mapping,key=lambda k:goals[uid][mapping[k]])
            else:choice=name if name in mapping else cases[uid]["methods"][name]["choice"]
            with np.load(HERE/"test/sealed"/(uid+"_"+choice+".npz"))as b:
                per[name]=dict(success=int(b["success"]),extra=int(int(b["fork"])>=0),choice=choice,steps=int(b["steps"]),calls=len(b["launch"]))
        rec.append(dict(id=uid,task=meta[uid]["task_name"],unseen=meta[uid]["meta"]["heldout"],both_eligible=all(cases[uid]["available"]),per=per))
    statistics={}
    for part,selection in (("all",rec),("both_eligible",[r for r in rec if r["both_eligible"]]),("source_instructions",[r for r in rec if not r["unseen"]]),("excluded_instructions",[r for r in rec if r["unseen"]])):
        if not selection:continue
        tasks=sorted({r["task"]for r in selection});rng=np.random.default_rng(2910)
        draws=rng.integers(0,len(tasks),(20000,len(tasks)));panel={}
        for name in names:
            cell=[r["per"][name]for r in selection]
            comparisons={}
            for ref in ("direct","fixed","direct_paid","always_early","always_late","transfer_signed","transfer_direct"):
                deltas=np.array([np.mean([r["per"][name]["success"]-r["per"][ref]["success"]for r in selection if r["task"]==task])for task in tasks])
                comparisons[ref]=dict(delta=float(deltas.mean()),task_bootstrap95=np.quantile(deltas[draws].mean(1),[.025,.975]).tolist())
            panel[name]=dict(success=sum(c["success"]for c in cell),n=len(cell),elective_calls=sum(c["extra"]for c in cell),
                             total_calls=sum(c["calls"]for c in cell),by_task={t:sum(r["per"][name]["success"]for r in selection if r["task"]==t)for t in tasks},
                             comparisons=comparisons)
        statistics[part]=panel
    json_file(HERE/"results.json",dict(decision_lock=digest(HERE/"decision_lock.json"),statistics=statistics,cases=rec))


def pipeline(width):
    if not (HERE/"weights_lock.json").exists():
        collect("calibration",width);fit()
        print("Source-only corrected-actuator clock fit locked.",flush=True)
    if not (HERE/"decision_lock.json").exists():
        collect("test",width);lock()
        print("All fresh choices locked before loading held-out physical rewards.",flush=True)
    score()


def scheduled():
    phase_done=LOCAL.parent/"phase_grid/live.complete"
    while not phase_done.exists():time.sleep(5)
    json_file(HERE/"started.json",dict(previous_native_complete=digest(phase_done),workers=2,
                                 protocol=digest(HERE/"protocol.json"),unix_time=time.time()))
    pipeline(2)
    paths=[p for part in ("calibration","test")for p in (HERE/part/"sealed").glob("*.npz")]
    assert len(paths)==315 and (HERE/"results.json").exists()
    release=LOCAL.parent/"handoff/lanes.ready"
    release.parent.mkdir(parents=True,exist_ok=True)
    json_file(release,dict(source="same_actuator",complete_native=len(paths),study_results=digest(HERE/"results.json"),workers_released=2))
    print("315 native futures complete. Both independent simulator slots released.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("stage","freeze","controls","calibration","test","fit","lock","score","pipeline","scheduled"))
    p.add_argument("--width",type=int);p.add_argument("--camera")
    a=p.parse_args()
    if a.action=="stage":stage(a.camera)
    elif a.action=="freeze":freeze_runtime()
    elif a.action=="controls":preflight_controls()
    elif a.action=="scheduled":scheduled()
    elif a.action in ("calibration","test"):
        assert a.width and 1<=a.width<=7
        collect(a.action,a.width)
    elif a.action=="pipeline":
        assert a.width and 1<=a.width<=7
        pipeline(a.width)
    else:{"fit":fit,"lock":lock,"score":score}[a.action]()
