"""Archive the public OpenPI miniature, check producer hashes and release only its own worker."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from audit import audit
from audit_feedback import audit as verify_feedback

ROOT=Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion/pi_mini")
WORKER=ROOT.parent/"workers/pi-mini"
TOOL=["python3","sim/fair_motion_study/worker.py"]
STOP=datetime.fromisoformat("2026-12-30T17:51:00+00:00")


def pull(final=False):
    host,port=subprocess.check_output(TOOL+["address","pi-mini"],text=True,timeout=65).split()
    ssh=["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=15",
         "-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+str(WORKER/"known_hosts"),
         "-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p",port]
    subprocess.run(["rsync","-rt","--delay-updates","--timeout=90","--exclude=*.part","--exclude=*optimizer.npz",
                    "--include=/runs/***","--include=/native/***","--include=/*.json","--include=/*.log","--include=/*.complete",
                    "--include=/data.ready","--exclude=*","-e",shlex.join(ssh),f"root@{host}:/workspace/fair_openpi/",str(ROOT)+"/"],
                   check=True,timeout=450)
    done=all((ROOT/name).exists() for name in ("fit.complete","native.complete","extended_fit.complete","extended_native.complete","feedback.complete"))
    if (done or final) and not (ROOT/"delivery.json").exists():
        lines=subprocess.check_output([*ssh,"root@"+host,
            "cd /workspace/fair_openpi && find runs native -type f \\( -name '*.msgpack' -o -name 'step*.json' -o -name 'extended_parent.json' -o -name '*.npz' \\) ! -name '*optimizer.npz' -exec sha256sum {} +"],text=True,timeout=300).splitlines()
        for line in lines:
            expected,name=line.split(maxsplit=1)
            if Path(name).is_absolute() or ".." in Path(name).parts:raise ValueError(name)
            with (ROOT/name).open("rb") as st:
                if hashlib.file_digest(st,"sha256").hexdigest()!=expected:raise ValueError(name)
        audit(ROOT)
        (ROOT/"producer.sha256").write_text("\n".join(lines)+"\n")
        (ROOT/"delivery.json").write_text(json.dumps(dict(files=len(lines),complete=done,utc=datetime.now(timezone.utc).isoformat()))+"\n")
    repair=ROOT.parent/"feedback_repair"
    repair.mkdir(exist_ok=True)
    subprocess.run(["rsync","-rt","--delay-updates","--timeout=120","--exclude=*.part","--exclude=*.tmp",
                    "--exclude=__pycache__","-e",shlex.join(ssh),f"root@{host}:/workspace/fair_motion_feedback/",str(repair)+"/"],
                    check=True,timeout=500)
    completed=(repair/"complete").is_file()
    if completed and not (repair/"delivery.json").is_file():
        lines=(repair/"checksums.sha256").read_text().splitlines()
        for line in lines:
            expected,name=line.split(maxsplit=1)
            path=Path(name)
            if path.is_absolute() or ".." in path.parts:raise ValueError(name)
            with (repair/path).open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=expected:raise ValueError(name)
        results=verify_feedback(repair)
        (repair/"delivery.json").write_text(json.dumps(dict(files=len(lines),starts=results["rows"],
            utc=datetime.now(timezone.utc).isoformat()))+"\n")
    return done and completed


def main():
    while datetime.now(timezone.utc)<STOP:
        try:
            if pull():break
        except Exception as exc:print(datetime.now(timezone.utc).isoformat(),repr(exc),flush=True)
        time.sleep(45)
    if not (ROOT/"delivery.json").exists() or not (ROOT.parent/"feedback_repair/delivery.json").exists():
        try:pull(final=True)
        except Exception as exc:print("Deadline snapshot",repr(exc),flush=True)
    subprocess.run(TOOL+["retire","pi-mini"],check=True)

if __name__=="__main__":main()

