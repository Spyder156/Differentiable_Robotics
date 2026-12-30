"""Share one auxiliary inference/tracing lane without racing the native simulators."""
import contextlib,fcntl,subprocess,time
from mirror import BASE,REMOTE


@contextlib.contextmanager
def optional_lane():
    with (BASE/'optional_inference.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        command="python -c \"from pathlib import Path as P; p=P('/sys/fs/cgroup/memory');stat=dict(v.split()for v in (p/'memory.stat').read_text().splitlines());print(int((p/'memory.limit_in_bytes').read_text())-int((p/'memory.usage_in_bytes').read_text())+int(stat['inactive_file']))\""
        while True:
            try:available=int(subprocess.check_output(REMOTE+[command]).strip())
            except (subprocess.CalledProcessError,ValueError):available=0
            if available>4_100_000_000 and not (BASE/'priority_restart.pending').exists():break
            print('Waiting for simulator working-set reserve',available,flush=True);time.sleep(35)
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
