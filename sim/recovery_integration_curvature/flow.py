"""Separate source fitting, decision seals and terminal-outcome access for every actuator."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

HERE=Path(__file__).resolve().parent
SSH=["bash",str(HERE.parent/"recovery_integration_model/remote.sh")]
REMOTE="/tmp/aktok_recovery_curvature"

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wait(p):
    while not p.exists():time.sleep(5)

def run(stage,items,dest):
    packet=io.BytesIO()
    with tarfile.open(fileobj=packet,mode="w") as tar:
        for name,data in items.items():
            contents=data.read_bytes() if isinstance(data,Path) else data
            entry=tarfile.TarInfo(name);entry.size=len(contents);tar.addfile(entry,io.BytesIO(contents))
    tmp=dest.with_suffix(".part")
    with tmp.open("wb") as out:subprocess.run([*SSH,f"cd {REMOTE} && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u heads.py {stage}"],
            input=packet.getvalue(),stdout=out,check=True)
    tmp.replace(dest)

def source(root,domain):
    if domain=="pi":
        p=root/"foundation_source/weights.json";wait(p);record=read(p)
        order=read(root/"foundation_source/protocol.json")["cases"]
        y={r["id"]:[v[1],v[2],v[0]] for r,v in zip(order,record["returns"])}
        return root/"transfer/pi/source_features.npz",y
    option=domain=="option"
    folder=root/("native/intent/gates" if option else "model")
    raw=read(folder/"source_manifest.json")["returns"]
    keys=("early_active","late_active","carry") if option else ("early_retry","late_retry","carry")
    return folder/("source_features.npz" if option else "gates/source_features.npz"),{rid:[r[k] for k in keys] for rid,r in raw.items()}

def target_data(root,target):
    return root/("transfer/pi/test_features.npz" if target=="pi" else "model/gates/test_features.npz")

def fit(root,domain):
    out=root/"curvature"/domain;out.mkdir(exist_ok=True)
    lock=out/"weights_lock.json"
    if lock.exists():return
    dataset,goals=source(root,domain);wait(dataset);assert len(goals)==60
    raw=json.dumps(goals,sort_keys=True).encode();(out/"source_goals.json").write_bytes(raw)
    weight=out/"weights.pt";run("fit",{"data.npz":dataset,"goals.json":raw},weight)
    receipt=dict(weights=sha(weight),source_features=sha(dataset),source_goals=sha(out/"source_goals.json"),protocol=sha(root/"curvature/protocol.json"))
    lock.write_text(json.dumps(receipt,indent=2)+"\n")
    print(domain,"fit complete",flush=True)

def predict(root,domain,targets):
    out=root/"curvature"/domain;source_lock=read(out/"weights_lock.json");weights=out/"weights.pt"
    assert source_lock["weights"]==sha(weights)
    receipt={}
    for target in targets:
        dataset=target_data(root,target);wait(dataset);dest=out/("decisions_"+target+".json")
        run("decide",{"data.npz":dataset,"weights.pt":weights},dest)
        assert len(read(dest))==90
        receipt[target]=dict(decisions=sha(dest),test_features=sha(dataset),source_weights=sha(weights))
    (out/"decision_lock.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(domain,"decisions sealed",targets,flush=True)

def main(root):
    subprocess.run([*SSH,"mkdir -p "+REMOTE],check=True)
    for src in (HERE/"heads.py",HERE.parent/"recovery_integration_model/gate.py"):
        with src.open("rb") as f:subprocess.run([*SSH,"cat > "+REMOTE+"/"+src.name],stdin=f,check=True)
    for domain,targets in (("option",["option"]),("act",["act","pi"]),("pi",["act","pi"])):
        fit(root,domain);predict(root,domain,targets)
    out=root/"curvature"
    (out/"decision_lock.json").write_text(json.dumps({k:sha(out/k/"decision_lock.json") for k in ("option","act","pi")},indent=2)+"\n")
    print("All curvature decisions sealed",flush=True)

if __name__=="__main__":main(Path(sys.argv[1]))
