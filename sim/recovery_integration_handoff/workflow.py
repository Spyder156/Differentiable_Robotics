"""Stream active-option histories, measure ordinary continuations, then score frozen exits."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import numpy as np

HERE=Path(__file__).resolve().parent
SSH=["bash",str(HERE.parent/"recovery_integration_model/remote.sh")]
BASE="/tmp/aktok_recovery_integration"
HERE_REMOTE="/tmp/aktok_recovery_handoff"
CAM="/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt"

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wait(p):
    while not p.exists():time.sleep(6)
def send(file,target):
    with file.open("rb") as f:subprocess.run([*SSH,"cat > "+target],stdin=f,check=True)
def receive(target,file):
    tmp=file.with_suffix(".part")
    with tmp.open("wb") as f:subprocess.run([*SSH,"cat "+target],stdout=f,check=True)
    assert sha(tmp)==subprocess.check_output([*SSH,"sha256sum "+target],text=True).split()[0];tmp.replace(file)
def original(root,split,rid):
    return root/"native/intent"/("calibration" if split=="source" else "test")/"late_active"/(rid+".npz")
def setup(root,split):
    deck=root/"handoff";spec=read(deck/"protocol.json");rows=[r for r in spec["rows"] if r["split"]==split]
    if (deck/(split+"_features.npz")).exists():return
    fields=("z","q","ticks","prev","launch","proposal","task_index","fork","id")
    bank={};tape=deck/(split+"_observations.tar")
    with tarfile.open(tape,"w") as tar:
        for r in rows:
            rid=r["id"];p=original(root,split,rid);wait(p)
            with np.load(p) as z:
                count=int(z["fork"])+56 if int(z["fork"])>=0 else len(z["a"])+1
                for key in ("a","q","physics","front_hash","launch","initial","fork"):
                    v=z[key]
                    if key in ("a","q","physics","front_hash"):v=v[:count]
                    bank[rid+"__"+key]=v
                b=io.BytesIO();np.savez_compressed(b,**{k:z[k] for k in fields})
                name=tarfile.TarInfo(rid+".npz");name.size=b.tell();b.seek(0);tar.addfile(name,b)
    bankfile=deck/(split+"_prefix.npz");np.savez_compressed(bankfile,**bank)
    send(bankfile,BASE+"/handoff_"+split+".npz")
    dest=deck/(split+"_features.npz");tmp=dest.with_suffix(".part")
    with tape.open("rb") as inp,tmp.open("wb") as out:
        subprocess.run([*SSH,f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python {HERE_REMOTE}/emissions.py"],stdin=inp,stdout=out,check=True)
    with np.load(tmp) as z:assert set(z["ids"].tolist())=={r["id"] for r in rows}
    tmp.replace(dest)

def physical(root,split):
    deck=root/"handoff";rows=[r for r in read(deck/"protocol.json")["rows"] if r["split"]==split]
    if len(list((deck/split/"exit_55").glob("*.npz")))==len(rows):return
    wait(deck/"lanes.ready")
    env=f"RECOVERY_INTEGRATION={BASE} INERTIA_V1C={CAM} PYTHONPATH={BASE}/gates OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
    cmd=f"cd {BASE} && env {env} python -u study/handoff_rollout.py {split} --width 2"
    subprocess.run([sys.executable,str(HERE.parent/"recovery_integration_native/relay.py"),str(root),*SSH,cmd],check=True)

def train(root):
    deck=root/"handoff"
    if (deck/"weights_lock.json").exists():return
    rows=[r for r in read(deck/"protocol.json")["rows"] if r["split"]=="source"]
    y={}
    for r in rows:
        rid=r["id"];y[rid]={}
        for mode in ("carry","exit_15","exit_55"):
            p=original(root,"source",rid) if mode=="carry" else deck/"source"/mode/(rid+".npz")
            with np.load(p) as z:y[rid][mode]=int(z["success"])
    manifest=deck/"source_manifest.json";manifest.write_text(json.dumps(dict(returns=y,actor_sha=read(deck/"protocol.json")["actor"]),indent=2)+"\n")
    for name in ("source_features.npz","source_manifest.json"):send(deck/name,HERE_REMOTE+"/"+name)
    subprocess.run([*SSH,f"cd {HERE_REMOTE} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python clock.py . fit"],check=True)
    for name in ("gate_audit.json","gates.pt"):receive(HERE_REMOTE+"/"+name,deck/name)
    assert read(deck/"gate_audit.json")["model_sha"]==sha(deck/"gates.pt")
    (deck/"weights_lock.json").write_text(json.dumps(dict(weights=sha(deck/"gates.pt"),source=sha(manifest),protocol=sha(deck/"protocol.json")))+"\n")

def decide(root):
    deck=root/"handoff";send(deck/"test_features.npz",HERE_REMOTE+"/test_features.npz")
    subprocess.run([*SSH,f"cd {HERE_REMOTE} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python clock.py . predict"],check=True)
    receive(HERE_REMOTE+"/decisions.json",deck/"decisions.json");records=read(deck/"decisions.json")
    assert records["weights"]==read(deck/"weights_lock.json")["weights"] and records["features"]==sha(deck/"test_features.npz")
    (deck/"decision_lock.json").write_text(json.dumps(dict(choices=sha(deck/"decisions.json"),weights=sha(deck/"weights_lock.json"),n=len(records["rows"])))+"\n")

def main(root):
    deck=root/"handoff";subprocess.run([*SSH,"mkdir -p "+HERE_REMOTE],check=True)
    for name in ("emissions.py","clock.py"):send(HERE/name,HERE_REMOTE+"/"+name)
    send(HERE.parent/"recovery_integration_model/gate.py",HERE_REMOTE+"/gate.py")
    send(HERE/"rollout.py",BASE+"/study/handoff_rollout.py");send(deck/"protocol.json",BASE+"/handoff_protocol.json")
    setup(root,"source");physical(root,"source");train(root)
    setup(root,"test");decide(root);physical(root,"test")
    (deck/"native.complete").touch()
    subprocess.run([sys.executable,str(HERE/"score.py"),str(root)],check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
