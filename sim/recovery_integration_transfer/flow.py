"""Verify replay inputs, fit on the project pod, and lock decisions before evaluation."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REMOTE="/tmp/aktok_recovery_transfer"
SSH=["bash",str(HERE.parent/"recovery_integration_model/remote.sh")]
PUBLIC=["bash",str(HERE.parent/"recovery_integration_mechanism/remote.sh")]
CAM="/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def get(path):
    return json.loads(path.read_text())

def write(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")

def send(file,name):
    with file.open("rb") as inp:
        subprocess.run([*SSH,f"cat > {REMOTE}/{name}.part && mv {REMOTE}/{name}.part {REMOTE}/{name}"],stdin=inp,check=True)

def receive(name,path):
    tmp=path.with_suffix(".recv")
    with tmp.open("wb") as out:
        subprocess.run([*SSH,f"cat {REMOTE}/{name}"],stdout=out,check=True)
    expected=subprocess.check_output([*SSH,f"sha256sum {REMOTE}/{name}"],text=True).split()[0]
    assert sha(tmp)==expected
    tmp.replace(path)

def wait(path):
    while not path.exists():time.sleep(7)

def prepare(root,domain,split):
    d=root/"transfer"/domain;d.mkdir(exist_ok=True)
    path=d/(split+"_features.npz")
    if path.exists():return
    if domain=="act":
        original=root/"model/gates"/path.name;wait(original)
        with np.load(original) as z:fields=dict(z)
        fields["queue"]*=fields["queue"][...,8:9].copy()
        np.savez_compressed(path,**fields)
    else:
        packets=root/"transfer"/split;packets.mkdir(exist_ok=True)
        n={"test":90,"source":60}[split]
        while len(list(packets.glob("*.npz")))!=n:
            subprocess.run([*PUBLIC,"pull",f"transfer/{split}/",str(packets)+"/"],check=True)
            if len(list(packets.glob("*.npz")))<n:time.sleep(10)
        tmp=path.with_suffix(".part")
        with tmp.open("wb") as out,subprocess.Popen(["tar","cf","-","-C",str(packets),"."],stdout=subprocess.PIPE) as pipe:
            subprocess.run([*SSH,f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 INERTIA_V1C={CAM} python -u {REMOTE}/encode.py"],
                           stdin=pipe.stdout,stdout=out,check=True)
            pipe.stdout.close()
            assert pipe.wait()==0
        with np.load(tmp) as f:assert len(f["ids"])==n
        tmp.replace(path)
    with np.load(path) as z:
        q=z["queue"]
        assert np.array_equal(q[...,7],q[...,8]) and np.all(q[...,7].sum(-1)<=10)
        assert np.isfinite(z["emission"]).all() and q.shape[-2:]==(20,9)

def train(root,domain):
    d=root/"transfer"/domain;work=domain
    if (d/"weights_lock.json").exists():return
    prepare(root,domain,"source")
    if domain=="act":
        manifest=get(root/"model/source_manifest.json")
    else:
        src=root/"foundation_source";wait(src/"decision_lock.json")
        w=get(src/"weights.json");rows=get(src/"protocol.json")["cases"]
        manifest=dict(returns={r["id"]:dict(zip(("carry","early_retry","late_retry"),y))
                      for r,y in zip(rows,w["returns"])},actor_sha="official pi05_libero")
    write(d/"source_manifest.json",manifest)
    send(d/"source_features.npz",domain+"/source_features.npz")
    send(d/"source_manifest.json",domain+"/source_manifest.json")
    subprocess.run([*SSH,f"cd {REMOTE} && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python train.py {work} fit"],check=True)
    for name in ("gates.pt","gate_audit.json"):receive(work+"/"+name,d/name)
    audit=get(d/"gate_audit.json");assert audit["model_sha"]==sha(d/"gates.pt")
    write(d/"weights_lock.json",dict(model=sha(d/"gates.pt"),source=sha(d/"source_features.npz"),
        outcomes=sha(d/"source_manifest.json"),protocol=sha(root/"transfer/protocol.json")))

def predict(root):
    for spin in ("act","pi"):prepare(root,spin,"test")
    receipt={}
    for src in ("act","pi"):
        weights=root/"transfer"/src/"weights_lock.json"
        for target in ("act","pi"):
            work=root/"transfer"/src
            data=root/"transfer"/target/"test_features.npz"
            send(data,src+"/test_features.npz")
            subprocess.run([*SSH,f"cd {REMOTE} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py {src} predict"],check=True)
            out=work/f"decisions_for_{target}.json"
            receive(src+"/test_decisions.json",out)
            sealed=get(out);assert sealed["source_weights"]==get(weights)["model"] and sealed["test_features"]==sha(data)
            receipt[src+"_to_"+target]=dict(decisions=sha(out),weights=sha(weights),features=sha(data))
    write(root/"transfer/decision_lock.json",receipt)
    print("Cross-motor choices sealed",flush=True)

def main(root):
    subprocess.run([*SSH,f"mkdir -p {REMOTE}/{{act,pi}}"],check=True)
    for name in ("encode.py","train.py"):send(HERE/name,name)
    send(HERE.parent/"recovery_integration_model/gate.py","gate.py")
    train(root,"act")
    prepare(root,"pi","test")
    train(root,"pi")
    predict(root)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
