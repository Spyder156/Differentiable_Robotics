"""Mirror the public worker until its predeclared panel finishes or its reservation ends."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from reference_verify import verify

root=Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion/reference")
worker=root.parent/"workers/public-reference"
worker_tool=["python3","sim/fair_motion_study/worker.py"]
stop=datetime.fromisoformat("2026-12-30T17:55:00+00:00")
remote="/workspace/fair_reference"
def sync(verified=False):
    host,port=subprocess.check_output(worker_tool+["address","public-reference"],text=True,timeout=75).split()
    ssh=["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=8","-o","ServerAliveInterval=10",
         "-o","ServerAliveCountMax=3","-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+str(worker/"known_hosts"),
         "-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p",port]
    subprocess.run(["rsync","-rt","--delay-updates","--timeout=90","--include=/trials/","--include=/trials/*.npz",
                    "--include=/protocol.json","--include=/goal_replay_*.jsonl","--include=/complete","--include=/*.log","--exclude=*","-e",shlex.join(ssh),
                    f"root@{host}:{remote}/",str(root)+"/"],check=True,timeout=200)
    studies={"teacher":"/workspace/fair_teacher","overlap_reference":"/workspace/fair_overlap_ref","binary":"/workspace/fair_binary","slip":"/workspace/fair_slip","calendar":"/workspace/fair_calendar"}
    for name,source in studies.items():
        dest=root.parent/name
        subprocess.run(["rsync","-rt","--delay-updates","--timeout=120","--exclude=*.part","--exclude=*.tmp",
                        "--exclude=*.sock","--exclude=__pycache__","-e",shlex.join(ssh),
                        f"root@{host}:{source}/",str(dest)+"/"],check=True,timeout=400)
    if (root/"complete").exists() and not verified:
        hashes=subprocess.check_output([*ssh,"root@"+host,f"cd {remote} && sha256sum trials/*.npz"],text=True,timeout=100)
        for line in hashes.splitlines():
            expected,name=line.split(maxsplit=1)
            if not name.startswith("trials/") or ".." in name:
                raise ValueError(name)
            with (root/name).open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest()==expected
        result=verify(root)
        assert result["completed"]==result["expected"]==len(hashes.splitlines())
        (root/"verified.json").write_text(json.dumps(dict(files=result["completed"],panels=result["panels"],
                prefixes=result["prefixes"],verified_utc=datetime.now(timezone.utc).isoformat()),indent=2))
        verified=True
    if not verified:return False
    for name in studies:
        dest=root.parent/name
        if (dest/"delivery.json").is_file():continue
        marker="finished" if name=="teacher" else "complete"
        if not (dest/marker).is_file():return False
        manifest="teacher_hashes.sha256" if name=="teacher" else "checksums.sha256"
        lines=(dest/manifest).read_text().splitlines()
        for line in lines:
            expected,filename=line.split(maxsplit=1)
            path=Path(filename)
            if path.is_absolute() or ".." in path.parts:raise ValueError(filename)
            with (dest/path).open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:raise ValueError(filename)
        if name=="teacher":
            outcome=json.loads((dest/"target_audit.json").read_text())
            assert sum(t["n"] for t in outcome["tables"].values())+len(outcome["unavailable"])==416
        elif name=="overlap_reference":
            assert len(lines)==208
        elif name=="binary":
            assert len(list(dest.glob("*/target/*.npz")))==448
        elif name=="slip":
            assert len(list((dest/"target").glob("*.npz")))==320
            assert len(json.loads((dest/"verified.json").read_text())["rows"])==120
        else:
            assert len(list((dest/"target").glob("*.npz")))==560
            assert json.loads((dest/"audit.json").read_text())["complete"]==80
        (dest/"delivery.json").write_text(json.dumps(dict(files=len(lines),utc=datetime.now(timezone.utc).isoformat()))+"\n")
    return True


def run():
    while datetime.now(timezone.utc)<stop:
        try:
            if sync((root/"verified.json").exists()):
                break
        except Exception as exc:
            print(datetime.now(timezone.utc).isoformat(),type(exc).__name__,str(exc),flush=True)
        time.sleep(40)
    if not (root/"verified.json").exists():
        try:
            sync()
            if (root/"protocol.json").is_file():
                verify(root)
        except Exception as exc:
            print("Deadline snapshot",repr(exc),flush=True)
    subprocess.run(worker_tool+["retire","public-reference"],check=True)
if __name__=="__main__":
    run()

