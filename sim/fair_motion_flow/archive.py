"""Archive flow runs to the research HDD and enforce the dedicated worker's reservation."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
from score import main as score_all

ROOT=Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion/flow")
WORKER=ROOT.parent/"workers/flow-expert"
TOOL=["python3","sim/fair_motion_study/worker.py"]
END=datetime.fromisoformat("2026-12-30T17:55:00+00:00")


def transfer(root,remote):
    host,port=subprocess.check_output(TOOL+["address","flow-expert"],text=True,timeout=70).split()
    ssh=["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=10",
         "-o","ServerAliveCountMax=3","-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+str(WORKER/"known_hosts"),
         "-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p",port]
    args=["rsync","-rt","--delay-updates","--timeout=120","--exclude=*.part","--exclude=restart.pt","--include=/runs/***",
          "--include=/native/***","--include=/*.json","--include=/*.log","--include=/*.complete","--include=/data.ready",
          "--exclude=*","-e",shlex.join(ssh),f"root@{host}:{remote}/",str(root)+"/"]
    subprocess.run(args,check=True,timeout=400)
    if (root/"fit.complete").exists() and (root/"native.complete").exists():
        if not (root/"delivery.json").exists():
            validate(ssh,host,root,remote)
        return True
    return False


def validate(ssh,host,root,remote):
    cmd=f"cd {remote} && find native runs -type f \\( -name '*.npz' -o -name 'step*.pt' -o -name 'step*.json' \\) -exec sha256sum {{}} +"
    producer=subprocess.check_output([*ssh,"root@"+host,cmd],text=True,timeout=300)
    hashes={}
    for line in producer.splitlines():
        expected,name=line.split(maxsplit=1)
        assert name.split('/')[0] in {"native","runs"} and ".." not in name
        with (root/name).open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        assert expected==actual
        hashes[name]=actual
    (root/"producer_hashes.json").write_text(json.dumps(hashes))
    score_all(root)
    (root/"delivery.json").write_text(json.dumps(dict(files=len(hashes),utc=datetime.now(timezone.utc).isoformat())))


def main():
    studies=[(ROOT,"/workspace/fair_flow"),(ROOT.parent/"anticipation","/workspace/fair_anticipation")]
    good=False
    while datetime.now(timezone.utc)<END:
        try:
            status=[transfer(*study) for study in studies]
            good=all(status)
            if good:break
        except Exception as error:print(type(error).__name__,str(error),flush=True)
        time.sleep(45)
    if not good:
        for root,remote in studies:
            try:transfer(root,remote);score_all(root)
            except Exception as error:print("Time-limited snapshot",repr(error),flush=True)
    subprocess.run(TOOL+["retire","flow-expert"],check=True)


if __name__=="__main__":main()

