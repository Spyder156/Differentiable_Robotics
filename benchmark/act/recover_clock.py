"""Recover only a naturally exited source replay assertion using the original stored group."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/workspace/standard_act')


def alive(pid, script):
    record = Path(f'/proc/{pid}/cmdline')
    try:
        return script.encode() in record.read_bytes().split(b'\0')
    except FileNotFoundError:
        return False


def main():
    name, original_pid = sys.argv[1:]
    assert name in ('warm', 'wide')
    path = ROOT / name
    script = f'{name}/code/{name}.py'
    logfile = path / ('dispatch.log' if name == 'warm' else 'logs/run.log')
    assert alive(int(original_pid), script)
    while alive(int(original_pid), script):
        if (ROOT / 'drain').exists() or (path / 'native_complete.json').exists():
            return
        time.sleep(15)
    if (ROOT / 'drain').exists() or (path / 'native_complete.json').exists():
        return
    tail = logfile.read_text()[-4000:]
    if "AssertionError: ('clock replay'," not in tail:
        raise SystemExit('Original helper exited for a different reason; human inspection required')
    if any(alive(p.name, script) for p in Path('/proc').iterdir() if p.name.isdecimal()):
        return
    env = os.environ.copy()
    search = ('followup/code','wide/code','code') if name == 'warm' else ('wide/code','code')
    env.update(PYTHONPATH=':'.join(str(ROOT / d) for d in search), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    receipt = path / 'source_replay_recovery.json'
    with receipt.open('x') as f:
        json.dump(dict(original_pid=int(original_pid), original_exit=tail.splitlines()[-1],
                       recovery='resume original stored native group under online-shape scorer', at=time.time()), f)
    with logfile.open('ab') as log:
        subprocess.run([sys.executable, '-u', script], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
