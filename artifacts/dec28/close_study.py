"""Bound the overnight four-worker reservation and verify receipts for the HDD archive."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

HDD=Path('/media/raghav/HardDrive1/ActionTokenisation')
ROLES={
    'clock':('/workspace/dec28/clock','dec28_clock',['authors/','__pycache__/']),
    'vision':('/workspace/aktok/dec28_straight','dec28_straight',['data/','__pycache__/']),
    'policy':('/workspace/aktok/dec28_policy','dec28_policy',['data/episodes/','data/table*','__pycache__/']),
    'recovery':('/workspace/dec28_recovery','dec28_recovery',['__pycache__/']),
}


def close(role):
    control=HDD/'dec28_workers'/role
    remote,local,skips=ROLES[role]
    if (control/'worker_retired.json').is_file():
        return
    host,port=(control/'address').read_text().split()
    shell=f'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o UserKnownHostsFile={control}/known_hosts -i {Path.home()}/.runpod/ssh/runpodctl-ssh-key -p {int(port)}'
    dest=HDD/local;dest.mkdir(exist_ok=True)
    copy=['rsync','-rt','--partial','--timeout=120','--exclude=*.part','-e',shell]
    for pattern in skips:
        copy.extend(['--exclude',pattern])
    copy.extend([f'root@{host}:{remote}/',str(dest)+'/'])
    status=subprocess.run(copy).returncode
    if status:
        if (control/'worker_retired.json').is_file():
            return
        raise RuntimeError(f'{role} rsync exited {status}')
    count=sum(1 for p in dest.rglob('*') if p.is_file())
    if not count:raise RuntimeError(f'{role} empty archive')
    (control/'close_archive.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),files=count,root=str(dest),remote=remote)))
    subprocess.run([sys.executable,'artifacts/dec28/workers.py','retire',role],check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--at',required=True);ap.add_argument('--roles',nargs='+',choices=ROLES,default=list(ROLES))
    args=ap.parse_args();due=datetime.fromisoformat(args.at).timestamp()
    while time.time()<due:time.sleep(min(50,due-time.time()))
    pending=set(args.roles)
    for attempt in range(12):
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            jobs={ex.submit(close,r):r for r in pending}
            for job in concurrent.futures.as_completed(jobs):
                r=jobs[job]
                try:job.result();pending.remove(r);print(r,'archived and released',flush=True)
                except Exception as e:print(r,str(e),flush=True)
        if not pending:break
        time.sleep(30)
    if pending:raise RuntimeError(sorted(pending))
