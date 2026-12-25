"""Run the registered new-instruction plan controls once, separately from the donor GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'foundation'))
from dispatch_donor import CANDIDATES, ROOT, available, ssh


def sync(args, retries=3):
    for attempt in range(retries):
        if subprocess.run(args).returncode == 0:
            return
        time.sleep(3*(attempt+1))
    raise RuntimeError('Study transfer failed: '+shlex.join(args))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('foundation', type=Path)
    p.add_argument('report', type=Path)
    a = p.parse_args()
    out = a.report/'plan_native_new'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.execution.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    assignment = out/'execution_host.json'
    donor = a.foundation/'donor_clock/selected.json'
    if not assignment.is_file():
        while not donor.is_file():
            time.sleep(20)
        donor_device = json.loads(donor.read_text())['device']
        candidates = [s for s in CANDIDATES if s[0] in ('c','d') and s[0] != donor_device]
        while True:
            with ThreadPoolExecutor(2) as pool:
                ready = list(pool.map(available, candidates))
            if any(ready):
                break
            time.sleep(30)
        device,host,port,marker,mutex = candidates[ready.index(True)]
        info = dict(device=device, host=host, port=port, marker=marker, mutex=mutex,
                    donor_device=donor_device, utc=datetime.now(timezone.utc).isoformat())
        tmp=assignment.with_suffix('.part')
        tmp.write_text(json.dumps(info,indent=2)); tmp.replace(assignment)
    info = json.loads(assignment.read_text())
    host, port = info['host'], info['port']
    name = 'plan_native_new'
    ssh_args = ssh(host,port)
    prior, mutex = ROOT+'/'+info['marker'], ROOT+'/'+info['mutex']
    launch = f'cd {ROOT}; nohup bash resource_code/launch_panel.sh {ROOT}/{name} {prior} {mutex} 17960 >{name}/logs/study.log 2>&1 </dev/null &'
    sync([*ssh_args,launch])
    print('Remote novel plan comparison assigned',info,flush=True)
    transport = shlex.join(ssh_args[:-1])
    b = next(s for s in CANDIDATES if s[0]=='b')
    b_transport = shlex.join(ssh(b[1], b[2])[:-1])
    while True:
        pull = ['rsync','-rt','--delay-updates','--include=/native/***','--include=/logs/***','--include=/complete',
                '--exclude=*','-e',transport,f'root@{host}:{ROOT}/{name}/',str(out)+'/']
        sync(pull)
        if (out/'native').is_dir():
            push = ['rsync','-rt','--delay-updates','--include=/native/***','--include=/execution_host.json',
                    '--include=/complete','--exclude=*','-e',b_transport,str(out)+'/',f'root@{b[1]}:{ROOT}/{name}/']
            sync(push)
        if (out/'complete').is_file():
            if len(list((out/'native').glob('*.npz'))) != 48:
                raise ValueError('Secondary panel receipt and expected episode count differ')
            return
        time.sleep(30)


if __name__=='__main__':
    main()
