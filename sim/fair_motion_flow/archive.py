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


def transfer():
    host,port=subprocess.check_output(TOOL+["address","flow-expert"],text=True,timeout=70).split()
    ssh=["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=10",
         "-o","ServerAliveCountMax=3","-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+str(WORKER/"known_hosts"),
         "-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p",port]
    args=["rsync","-rt","--delay-updates","--timeout=120","--exclude=*.part","--exclude=restart.pt","--include=/runs/***",
          "--include=/native/***","--include=/*.json","--include=/*.log","--include=/*.complete","--include=/data.ready",
          "--exclude=*","-e",shlex.join(ssh),f"root@{host}:/workspace/fair_flow/",str(ROOT)+"/"]
    subprocess.run(args,check=True,timeout=400)
    if (ROOT/"fit.complete").exists() and (ROOT/"native.complete").exists():
        validate(ssh,host);return True
    return False


def validate(ssh,host):
    cmd="cd /workspace/fair_flow && find native runs -type f \\( -name '*.npz' -o -name 'step*.pt' -o -name 'step*.json' \\) -exec sha256sum {} +"
    producer=subprocess.check_output([*ssh,"root@"+host,cmd],text=True,timeout=300)
    hashes={}
    for line in producer.splitlines():
        expected,name=line.split(maxsplit=1)
        assert name.split('/')[0] in {"native","runs"} and ".." not in name
        with (ROOT/name).open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        assert expected==actual
        hashes[name]=actual
    (ROOT/"producer_hashes.json").write_text(json.dumps(hashes))
    score_all(ROOT)
    (ROOT/"delivery.json").write_text(json.dumps(dict(files=len(hashes),utc=datetime.now(timezone.utc).isoformat())))


def main():
    good=False
    while datetime.now(timezone.utc)<END:
        try:
            good=transfer()
            if good:break
        except Exception as error:print(type(error).__name__,str(error),flush=True)
        time.sleep(45)
    if not good:
        try:transfer();score_all(ROOT)
        except Exception as error:print("Time-limited snapshot",repr(error),flush=True)
    subprocess.run(TOOL+["retire","flow-expert"],check=True)


if __name__=="__main__":main()

