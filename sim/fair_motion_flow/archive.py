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
    if root.name in ("correction","overlap","anticipation_controls","disturbance_tapes","tape_replication"):
        args=["rsync","-rt","--delay-updates","--timeout=120","--exclude=*.part","--exclude=*.sock",
              "--exclude=__pycache__","--exclude=*.tmp","-e",shlex.join(ssh),f"root@{host}:{remote}/",str(root)+"/"]
        subprocess.run(args,check=True,timeout=600)
        if not (root/"complete").exists():return False
        if (root/"delivery.json").exists():return True
        manifest=(root/"checksums.sha256").read_text().splitlines()
        for line in manifest:
            expected,name=line.split(maxsplit=1)
            path=Path(name)
            if path.is_absolute() or ".." in path.parts:raise ValueError(name)
            with (root/path).open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:raise ValueError(name)
        if root.name=="correction":
            audited=json.loads((root/"handoff_audit.json").read_text())
            assert audited["source_files"]==360
            for arm in ("demo","visited"):score_all(root/arm)
        elif root.name=="overlap":
            score_all(root)
            assert len(list((root/"native/step9600_seed11").glob("*.npz")))+len(list((root/"native/step9600_seed11").glob("*.unavailable")))==624
        elif root.name in ("disturbance_tapes","tape_replication"):
            from verify_tapes import verify
            verify(root)
        else:
            for name in ("no_sensor_loss","no_action_input"):
                assert len(list((root/name/"runs").glob("*/step9600.pt")))==9
                assert len(list((root/name/"native").glob("*/*.npz")))==720
                score_all(root/name)
        (root/"delivery.json").write_text(json.dumps(dict(files=len(manifest),utc=datetime.now(timezone.utc).isoformat())))
        return True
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
    studies=[(ROOT,"/workspace/fair_flow"),(ROOT.parent/"anticipation","/workspace/fair_anticipation"),
             (ROOT.parent/"correction","/workspace/fair_correction"),(ROOT.parent/"overlap","/workspace/fair_overlap"),
             (ROOT.parent/"anticipation_controls","/workspace/fair_anticipation_controls"),
             (ROOT.parent/"disturbance_tapes","/workspace/fair_motion_tapes"),
             (ROOT.parent/"tape_replication","/workspace/fair_tape_replication")]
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

