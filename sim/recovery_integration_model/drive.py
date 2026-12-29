"""Stream this pod's native recordings back to its in-place fit, verifying each HDD result."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare import build, digest


CODE=Path(__file__).resolve().parent
HDD=Path("/media/raghav/HardDrive1/ActionTokenisation/recovery_integration")
NATIVE=HDD/"native"
LOCAL=HDD/"model"
WORK="/tmp/aktok_recovery_integration_model"
REMOTE=["bash",str(CODE/"remote.sh")]


def json_file(path,data):
    temp=path.with_suffix(".json.partial")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)


def remote(cmd,**kwargs):
    return subprocess.run(REMOTE+[cmd],check=True,**kwargs)


def put(path,name):
    with path.open("rb")as stream:
        remote(f"cat > {WORK}/{name}.receiving && mv {WORK}/{name}.receiving {WORK}/{name}",stdin=stream)


def grab(name,local):
    local.parent.mkdir(exist_ok=True,parents=True)
    temp=local.with_suffix(local.suffix+".receiving")
    with temp.open("wb")as stream:
        remote(f"cat {WORK}/{name}",stdout=stream)
    local_hash=digest(temp)
    remote_hash=remote(f"sha256sum {WORK}/{name}",capture_output=True,text=True).stdout.split()[0]
    if local_hash!=remote_hash:
        raise IOError(f"HDD hash differs from producer for {name}")
    temp.replace(local)
    return local_hash


def wait_for(files):
    while not all(p.is_file() and p.stat().st_size for p in files):
        time.sleep(8)


def roster(split):
    protocol=json.loads((NATIVE/"protocol.json").read_text())
    return [r["id"]for r in protocol["rows"]if r["split"]==split]


def stream(folder,names,command,stdout):
    p=subprocess.Popen(["tar","-C",str(folder),"-cf","-","--",*names],stdout=subprocess.PIPE)
    try:
        remote(command,stdin=p.stdout,stdout=stdout)
    finally:
        p.stdout.close()
        status=p.wait()
    if status:raise RuntimeError(f"Native source stream failed: tar code {status}")


def features(split):
    suffix="_carry.npz" if split=="source" else ".npz"
    folder=NATIVE/split/("branches" if split=="source" else "observations")
    ids=roster(split);assert len(ids)==(60 if split=="source" else 90)
    names=[k+suffix for k in ids];wait_for([folder/n for n in names])
    out=LOCAL/"gates"/(split+"_features.npz");tmp=out.with_suffix(".writing")
    with tmp.open("wb")as bf:
        stream(folder,names,f"cd {WORK} && nice -n 5 python -B code/collect_features.py {WORK}",bf)
    import numpy as np
    with np.load(tmp)as d:
        assert ids==d["ids"].tolist() and d["emission"].shape==(len(ids),2,9,192)
        assert all(digest(folder/name)==h for name,h in zip(names,d["source_digests"]))
    tmp.replace(out)
    put(out,out.name)
    print(f"{split} causal features {digest(out)}",flush=True)


def support():
    labels=json.loads((NATIVE/"protocol.json").read_text())["arms"]
    wait_for([NATIVE/"source/branches"/(k+"_"+branch+".npz")for k in roster("source")for branch in labels])
    build(NATIVE,LOCAL)
    put(LOCAL/"source_manifest.json","source_manifest.json")
    (LOCAL/"support.ready").write_text(digest(LOCAL/"source_manifest.json"))


def archive(tag):
    name=f"models/{tag}";info=LOCAL/(name+".json");model=LOCAL/(name+".pt")
    while True:
        if info.is_file() and model.is_file():
            if digest(model)!=json.loads(info.read_text())["checkpoint_sha256"]:raise IOError(tag)
            break
        check=remote(f"test -s {WORK}/{name}.json && echo ready || true",capture_output=True,text=True)
        if check.stdout.strip()=="ready":
            text=remote(f"cat {WORK}/{name}.json",capture_output=True,text=True).stdout
            expected=json.loads(text)
            actual=grab(name+".pt",model)
            assert actual==expected["checkpoint_sha256"],tag
            json_file(info,expected)
            break
        time.sleep(7)
    # Producer blocks before the next output. Remove only this byte-verified duplicate.
    remote(f"touch {WORK}/{name}.archived && rm -f {WORK}/{name}.pt")
    print("Archived",tag,digest(model),flush=True)


def archive_all():
    for seed in (11,22,33):
        for kind in ("ordinary","corrected"):
            archive(f"{kind}_{seed}")


def motors():
    wait_for([LOCAL/"support.ready"])
    names=(LOCAL/"source_files.txt").read_text().splitlines()
    with (LOCAL/"logs/motor.log").open("a")as log:
        stream(NATIVE/"source/branches",names,f"cd {WORK} && OMP_NUM_THREADS=2 nice -n 8 python -Bu code/motor.py {WORK}",log)
    (LOCAL/"motor.complete").write_text("All six registered fits archived\n")


def gates():
    features("source")
    wait_for([LOCAL/"support.ready"])
    with (LOCAL/"logs/clock.log").open("a")as log:
        remote(f"cd {WORK} && OMP_NUM_THREADS=2 nice -n 8 python -Bu code/gate.py {WORK} fit",stdout=log,stderr=log)
    g=LOCAL/"gates"
    weights=grab("gates.pt",g/"gates.pt")
    audit=grab("gate_audit.json",g/"gate_audit.json")
    json_file(g/"weights_lock.json",dict(weights_sha256=weights,fit_audit_sha256=audit,
              original_camera_actor=json.loads((LOCAL/"source_manifest.json").read_text())["actor_sha"],
              source_manifest=digest(LOCAL/"source_manifest.json"),source_features=digest(g/"source_features.npz"),
              source_only=True,code={n:digest(CODE/n)for n in ("gate.py","stream_clock.py","collect_features.py")}))
    print("Gate weights sealed",weights,flush=True)
    features("test")
    remote(f"cd {WORK} && OMP_NUM_THREADS=2 python -B code/gate.py {WORK} predict")
    decisions=grab("test_decisions.json",g/"test_decisions.json")
    dd=json.loads((g/"test_decisions.json").read_text());assert [r["id"]for r in dd["rows"]]==roster("test")
    json_file(g/"decision_lock.json",dict(decisions_sha256=decisions,weights_lock_sha256=digest(g/"weights_lock.json"),
                cases=90,test_features_sha256=digest(g/"test_features.npz"),uses_test_outcomes=False))
    print("All 90 paired decisions sealed",decisions,flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("task",choices=("support","archive","motors","gates"))
    args=arg.parse_args()
    {"support":support,"archive":archive_all,"motors":motors,"gates":gates}[args.task]()
