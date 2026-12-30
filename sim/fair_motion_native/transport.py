"""Stream native payloads from one scoped worker to the HDD with acknowledged hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run(a):
    ssh=["ssh","-o","BatchMode=yes","-o","ServerAliveInterval=15","-i",str(a.identity),"-p",str(a.ssh_port),a.host]
    root=shlex.quote(a.remote);a.out.mkdir(parents=True,exist_ok=True)
    known={str(p.relative_to(a.out)):sha(p) for p in a.out.rglob("trials/*/*.npz")}
    subprocess.run(ssh+[f"cat > {root}/resume_{a.name}.json"],input=json.dumps(known).encode(),check=True)
    env=f"PYTHONPATH=$PWD/code:$PWD/legacy/code:$PWD/actor:$PWD/inputs OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER=$PWD/inputs/sim_server.py"
    args=shlex.join(["python","-u",({"shift_rate":"code/shift_rate.py","campaign":"code/campaign.py","intact":"code/supplement.py","literal":"code/supplement.py","opposite":"code/opposite.py","reserve":"code/reserve.py","native_rate":"code/native_rate.py","bridge":"code/bridge_native.py","cost_confirmation":"code/cost_confirmation.py"}.get(a.study,"code/intact_waves.py" if a.study.startswith("intact_") else "code/runner.py")),"--root",".","--name",a.name,"--study",a.study,"--width",str(a.width),"--port",str(a.native_port),"--until",str(a.until)])
    with (a.out/(a.name+".log")).open("ab") as log:
        p=subprocess.Popen(ssh+[f"cd {root} && export {env} && {args}"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            while line:=p.stdout.readline():
                r=json.loads(line);name=Path(r["name"])
                assert ".." not in name.parts and not name.is_absolute() and 0<r["size"]<100_000_000
                dest=a.out/name;dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.name+"."+a.name+".part")
                amt=r["size"];h=hashlib.sha256()
                with tmp.open("wb") as f:
                    while amt:
                        block=p.stdout.read(min(amt,1<<20))
                        if not block:raise EOFError(name)
                        f.write(block);h.update(block);amt-=len(block)
                    f.flush();os.fsync(f.fileno())
                assert h.hexdigest()==r["sha256"]
                if dest.exists():assert sha(dest)==r["sha256"],dest
                tmp.replace(dest)
                with (a.out/("transfers_"+a.name+".jsonl")).open("a") as f:
                    f.write(json.dumps(r)+"\n")
                p.stdin.write((r["sha256"]+"\n").encode());p.stdin.flush()
        finally:p.stdin.close()
        if p.wait():raise RuntimeError(f"native producer failed; see {log.name}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("host","name","study","remote"):p.add_argument("--"+key,required=True)
    for key in ("width","ssh-port","native-port","until"):p.add_argument("--"+key,type=int,required=True)
    p.add_argument("--identity",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
