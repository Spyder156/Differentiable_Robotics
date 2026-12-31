"""Run the registered terminal-to-mixer experiment on the existing separate expert host."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
import hashlib

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
H=Path("/media/raghav/HardDrive1/ActionTokenisation/attention_motor")
DEST=H/"attention_credit";NATIVE=H/"native"
REMOTE="/workspace/attention_credit";HOST=["bash","sim/attention_expert/host.sh"]


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def stage(items):
    with subprocess.Popen(HOST+[f"mkdir -p {REMOTE} && tar --no-same-owner -xf - -C {REMOTE}"],stdin=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdin,mode="w|") as t:
            for src,rel in items:t.add(src,arcname=rel)
        proc.stdin.close();assert proc.wait()==0

def receive(names):
    with subprocess.Popen(HOST+[f"cd {REMOTE}/out && tar -cf - "+" ".join(names)],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as t:
            observed=[]
            for item in t:
                if item.name not in names or not item.isfile():raise ValueError(item.name)
                dest=DEST/item.name;dest.parent.mkdir(parents=True,exist_ok=True);part=dest.with_suffix(dest.suffix+".part")
                data=t.extractfile(item).read();assert len(data)==item.size;part.write_bytes(data);part.replace(dest);observed.append(item.name)
        assert set(observed)==set(names) and proc.wait()==0

def run(phase, program="run.py"):
    cmd=f"cd {REMOTE} && PYTHONPATH=$PWD/code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u code/{program} {phase} native out parent/two_11.pt"
    subprocess.run(HOST+[cmd],check=True,timeout=900)

def main():
    DEST.mkdir(exist_ok=True)
    source=list((HERE/f,"code/"+f) for f in ("run.py","mixer.py","protocol.json","live.py","history.py"))
    source.append((REPO/"probe/attention_motor.py","code/attention_motor.py"))
    source.extend((H/"goal_fit"/f,"parent/"+f) for f in ("two_11.pt","two_11.json"))
    stage(source)
    counts={"fit":108,"validation":54,"test":88}
    start=time.monotonic()
    for s,n in counts.items():
        folder=NATIVE/"forks"/s;roster=json.loads((NATIVE/"protocol.json").read_text())["forks"][s];assert len(roster)==n
        while not all((folder/"exposed"/(r["id"]+".npz")).is_file() for r in roster):
            if time.monotonic()-start>8*3600:raise TimeoutError(s)
            time.sleep(8)
        items=[(folder/"exposed"/(r["id"]+".npz"),f"native/forks/{s}/exposed/{r['id']}.npz") for r in roster]
        if s!="test":
            while not (folder/"verified.json").is_file():time.sleep(8)
            proof=json.loads((folder/"verified.json").read_text());assert digest(folder/"rewards.json")==proof["rewards_sha"]
            items.append((folder/"rewards.json",f"native/forks/{s}/rewards.json"))
        stage(items)
        if s=="validation" and not (DEST/"training.json").exists():
            run("fit")
            files=[f"fit/{mode}_{seed}.pt" for mode in ("trained_turn","trained_state","fixed_turn","fixed_state") for seed in (11,22,33)]
            receive(files+["protocol.json","training.json"])
            rec=json.loads((DEST/"training.json").read_text())
            assert all(digest(DEST/f)==rec["models"][Path(f).stem]["sha256"] for f in files)
            print("12 source models verified",digest(DEST/"training.json"),flush=True)
        if s=="test" and not (DEST/"held_lock.json").exists():
            run("seal");run("seal","history.py");receive(["history_lock.json","held_lock.json"])
            held=json.loads((DEST/"held_lock.json").read_text());assert len(held["all_ids"])==88 and held["training_sha"]==digest(DEST/"training.json")
            assert all(digest(folder/"exposed"/(k+".npz"))==v for k,v in held["digests"].items())
            print("Independent 88-case hold sealed",digest(DEST/"held_lock.json"),flush=True)
    folder=NATIVE/"forks/test"
    while not (folder/"verified.json").is_file():time.sleep(8)
    assert digest(folder/"rewards.json")==json.loads((folder/"verified.json").read_text())["rewards_sha"]
    stage([(folder/"rewards.json","native/forks/test/rewards.json")]);run("score");run("grade","history.py");receive(["results.json","history_results.json"])
    assert json.loads((DEST/"results.json").read_text())["lock_sha"]==digest(DEST/"held_lock.json")
    print("Physical outcome verification finished",flush=True)

if __name__=="__main__":main()
