"""Resumable host coordinator. Fits run on the existing native worker; labels stay segregated."""
import argparse
import io
from pathlib import Path
import subprocess
import tarfile
import time

from protocol import BASE,OUT,HERE,save,sha
from data import read
from bridge import source_paths,observe,released
from score import grade

REMOTE="/workspace/attention_native";WORK=REMOTE+"/selector";HOST=["bash","probe/attention_rollout_host.sh"]
ENV=f"cd {WORK} && export PYTHONPATH={WORK}/code:{REMOTE}/code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && "
SPLITS=("fit","validation","test","disturbed")


def run(command):
    subprocess.run(HOST+[command],check=True,timeout=300)


def send(base,names,dest=WORK):
    command=f"mkdir -p {dest} && tar --no-same-owner -xf - -C {dest}"
    with subprocess.Popen(HOST+[command],stdin=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdin,mode="w|") as t:
            for name in names:t.add(Path(base)/name,arcname=name)
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("Remote staging failed")


def receive(names):
    with subprocess.Popen(HOST+[f"cd {WORK} && tar -cf - "+" ".join(names)],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as t:
            got=[]
            for m in t:
                if m.name not in names or not m.isfile():raise RuntimeError("Unexpected downloaded artifact")
                out=OUT/m.name;out.parent.mkdir(parents=True,exist_ok=True)
                content=t.extractfile(m).read()
                if len(content)!=m.size:raise IOError("Incomplete transfer")
                part=out.with_suffix(out.suffix+".part");part.write_bytes(content);part.replace(out);got.append(m.name)
        if proc.wait()!=0 or set(got)!=set(names):raise IOError("Missing remote output")


def install():
    modules=sorted(p.name for p in HERE.glob("*.py"))
    send(HERE,modules,WORK+"/code")
    # Install thin wrappers under the import names used by the simulator. Shared comparison
    # modules remain in a dedicated directory on this already authorized worker.
    wrapper="""import sys
sys.path.insert(0,'/workspace/attention_native/selector/code')
from runtime import Selector
from common_runtime import RollingSelector
"""
    with subprocess.Popen(HOST+[f"cat > {REMOTE}/code/attention_selector_runtime.py"],stdin=subprocess.PIPE) as p:
        p.stdin.write(wrapper.encode());p.stdin.close();assert p.wait()==0
    send(OUT,["protocol.json","secondary_protocol.json","imitation/models/weights.npz","imitation/models/model_lock.json"])
    run(ENV+"python code/checks.py")


def process(secondary=False):
    started=time.monotonic()
    while not (OUT/"imitation/complete.json").exists():
        time.sleep(10)
    install()
    if secondary:stages=("disturbed",)
    else:stages=("fit","validation","test")
    while True:
        did=False
        for s in stages:
            native=BASE/"native";roster,folder,_=source_paths(native,s)
            local=OUT/s
            if not(local/"time_verified.json").is_file() and all((folder/"exposed"/(c["id"]+".npz")).is_file() for c in roster):
                observe(native,OUT,s)
                send(OUT,[s+"/"+k for k in ("observed.npz","sensor_lock.json","enrolled.json")])
                run(ENV+f"python code/native_time.py {WORK} {s} {REMOTE}/exposed/{s} {REMOTE}/models/two_11.pt")
                receive([s+"/time_features.npz",s+"/time_verified.json"]);did=True
                assert read(local/"time_verified.json")["features"]==sha(local/"time_features.npz")
                print("Normalized measured observations",s,flush=True)
            if s in ("fit","validation") and not(local/"rewards.json").is_file() and (folder/"verified.json").is_file():
                released(native,OUT,s);send(OUT,[s+"/rewards.json"]);did=True
        primary=OUT/"models/weights_lock.json";second=OUT/"time_models/lineage.json"
        if not secondary and all((OUT/s/"time_verified.json").is_file() and (OUT/s/"rewards.json").is_file() for s in ("fit","validation")):
            if not primary.is_file():
                run(ENV+f"python code/fit.py {WORK}")
                receive(["models/selector_weights.npz","models/weights_lock.json"])
                run(f"cd {WORK} && cp models/selector_weights.npz selector_weights.npz")
                assert sha(OUT/"models/selector_weights.npz")==read(primary)["weights_sha256"];did=True
                print("Primary native return weights locked",flush=True)
            if not second.is_file():
                run(ENV+f"python code/train_native_time.py {WORK}")
                receive(["time_models/weights.npz","time_models/model_lock.json","time_models/lineage.json"]);did=True
        target="disturbed" if secondary else "test";dest=OUT/target
        if second.is_file() and (dest/"time_verified.json").is_file() and not(dest/"all_choices_lock.json").is_file():
            run(ENV+f"python code/decision.py {WORK} --part {target} && python code/secondary_decision.py {WORK} --part {target}")
            receive([target+"/"+v for v in ("decisions.json","decision_lock.json","time_decisions.json","imitation_decisions.json","all_choices_lock.json")])
            seal=read(dest/"all_choices_lock.json");assert seal["primary"]==sha(dest/"decision_lock.json")
            for kind in ("time","imitation"):assert seal["secondary"][kind]["choices"]==sha(dest/(kind+"_decisions.json"))
            print("All prospective decisions sealed",target,sha(dest/"all_choices_lock.json"),flush=True);did=True
        if (dest/"all_choices_lock.json").exists() and (BASE/"native/forks"/target/"verified.json").is_file():
            released(BASE/"native",OUT,target)
            if not secondary:grade(OUT)
            from secondary_report import run as compare
            compare(OUT,target)
            print("Released fully measured endpoint",target,flush=True);break
        if not did:time.sleep(10)
        if time.monotonic()-started>10*3600:raise TimeoutError("Native cohort has not arrived within guard")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--disturbed",action="store_true");process(p.parse_args().disturbed)
