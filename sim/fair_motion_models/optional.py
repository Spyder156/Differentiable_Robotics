"""Admit source-only jobs on one auxiliary lane with a protected native working-set reserve."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from mirror import BASE, REMOTE

MEMORY = '''python -c "from pathlib import Path as P; p=P('/sys/fs/cgroup/memory'); s=dict(v.split() for v in (p/'memory.stat').read_text().splitlines()); print(int((p/'memory.limit_in_bytes').read_text())-int((p/'memory.usage_in_bytes').read_text())+int(s['inactive_file']))"'''


def process_start(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (FileNotFoundError,ProcessLookupError):
        return None


def admitted(ticket,queue):
    candidates=[]
    for p in queue.glob('*.json'):
        try:
            info=json.loads(p.read_text())
        except (OSError,ValueError):
            continue
        if process_start(info['pid'])==info['start']:
            candidates.append((info['priority'],info['entered'],p.name))
    return bool(candidates) and min(candidates)[2]==ticket.name


@contextlib.contextmanager
def optional_lane():
    script=Path(sys.argv[0]).stem;rank={'curvature_recovery':0,'curvature_last':0,'angle_full_dispatch':0,'bridge_dispatch':1,'bend_view':2,'quota_dispatch':2}.get(script,3)
    queue=BASE/'optional_queue';queue.mkdir(exist_ok=True);pid=os.getpid();ticket=queue/f'{script}_{pid}.json';now=time.time_ns();tmp=ticket.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(pid=pid,start=process_start(pid),priority=rank,entered=now)));tmp.replace(ticket)
    try:
        with (BASE/'optional_inference.lock').open('a')as lock:
            while True:
                if admitted(ticket,queue) and not (BASE/'priority_restart.pending').exists():
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(4);continue
                    try:
                        available=int(subprocess.check_output(REMOTE+[MEMORY]).strip())
                    except (subprocess.CalledProcessError,ValueError):
                        available=0
                    if available>4_100_000_000:break
                    fcntl.flock(lock,fcntl.LOCK_UN);print('Waiting for simulator working-set reserve',available,flush=True)
                time.sleep(12)
            try:yield
            finally:fcntl.flock(lock,fcntl.LOCK_UN)
    finally:
        ticket.unlink(missing_ok=True)
