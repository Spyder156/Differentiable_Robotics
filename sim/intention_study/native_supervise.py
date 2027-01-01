"""Guard an enrolled physical worker and release only that worker after its final handshake."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

R=Path('/workspace/intention_study')
N=R/'native'
ORIGINAL=['python','-u','code/native_run.py','--width','8','--port','31920']
GUARDED=['python','-u','native/guard_code/native_run.py','--width','8','--port','31920','--exit-when-complete']


def read(p):
    return json.loads(p.read_text())


@contextmanager
def task_lock():
    with (N/'runner.mutex').open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield handle


def finish_original():
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.joinpath('cwd').resolve()!=R:
                continue
            argv=p.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
            if argv==ORIGINAL:
                status=dict(line.split(':',1) for line in p.joinpath('status').read_text().splitlines() if ':' in line)
                ignores_interrupt=bool(int(status['SigIgn'].strip(),16)&(1<<(signal.SIGINT-1)))
                os.kill(int(p.name),signal.SIGTERM if ignores_interrupt else signal.SIGINT)
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue


def main():
    os.chdir(R)
    needed={}
    for filename in ('panels.json','return_panels.json','weight_panels.json'):
        needed.update({(v['tag'],case):True for v in read(N/filename)['variants'] for case in v['cases']})
    assert len(needed)==3120
    while True:
        have={(p.parent.name,p.stem) for p in (N/'digests').glob('*/*.json')}
        assigned=needed.keys()
        routing=N/'parallel_assignment.json'
        if routing.is_file():
            transfer=set(read(routing)['external_tags'])
            assigned={key for key in needed if key[0] not in transfer}
            assert len(assigned)==2640
        weight_route=N/'weight_assignment.json'
        if weight_route.is_file():
            transfer=set(read(weight_route)['all_tags'])
            assigned={key for key in assigned if key[0] not in transfer}
            assert len(assigned)==2160
        if assigned<=have and (N/'core.complete').is_file():
            finish_original()
            with task_lock() as lock:
                if lock is not None:
                    listening={int(row.split()[1].split(':')[-1],16) for table in ('/proc/net/tcp','/proc/net/tcp6') for row in Path(table).read_text().splitlines()[1:] if row.split()[3]=='0A'}
                    if any(port in listening for port in range(31920,31928)):
                        time.sleep(3)
                        continue
                    dest=N/'core_worker_released.json'
                    tmp=dest.with_suffix('.tmp')
                    tmp.write_text(json.dumps(dict(enrolled=len(assigned),port=31920,mutex_released=True,all_eight_simulators_unbound=True))+'\n')
                    tmp.replace(dest)
                    return
            time.sleep(10)
            continue
        with task_lock() as lock:
            if lock is not None:
                env=dict(os.environ,PYTHONPATH=str(N/'guard_code')+':'+str(R/'code'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
                with (N/'logs/runner-recovery.log').open('a') as log:
                    print('Resuming outstanding physical files',time.time(),flush=True)
                    subprocess.run(GUARDED,env=env,pass_fds=(lock.fileno(),),stdout=log,stderr=subprocess.STDOUT)
        time.sleep(20)

if __name__=='__main__':
    main()
