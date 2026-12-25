"""Claim one verified, released RunPod once; mirror its paired donor-clock control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT='/workspace/aktok/multichunk'
CANDIDATES=[
    ('c','149.36.0.171',23063,'predictive_token/outcomes.json','predictive_token/launch.mutex'),
    ('b','176.124.69.197',16928,'plan_native_new/complete','plan_native_long/launch.mutex'),
    ('d','149.36.1.7',24387,'foundation_scale/complete','foundation_scale/launch.mutex')]


def ssh(host,port):
    key=Path.home()/'.runpod/ssh/runpodctl-ssh-key'
    return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-i',str(key),'-p',str(port),'root@'+host]


def available(candidate):
    device,host,port,marker,mutex=candidate
    check=f'cd {ROOT} && test -e {marker} && test -e {mutex} && flock -xn {mutex} true'
    if device!='c':check+=' && test -s foundation/cross_device_ready.json'
    check+=' && test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 17500'
    return subprocess.run([*ssh(host,port),check],capture_output=True).returncode==0


def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);a=p.parse_args()
    out=a.archive/'donor_clock';out.mkdir(exist_ok=True)
    with (out/'.dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        selected=out/'selected.json'
        if not selected.exists():
            while True:
                with ThreadPoolExecutor(max_workers=3) as workers:slots=list(workers.map(available,CANDIDATES))
                if any(slots):break
                time.sleep(40)
            device,host,port,marker,mutex=CANDIDATES[slots.index(True)]
            info=dict(device=device,host=host,port=port,marker=marker,mutex=mutex,utc=datetime.now(timezone.utc).isoformat())
            tmp=selected.with_suffix('.part');tmp.write_text(json.dumps(info,indent=2));tmp.replace(selected)
        info=json.loads(selected.read_text());host=info['host'];port=info['port'];device=info['device']
        cmd=f'cd {ROOT}/foundation/donor_clock; nohup bash launch_donor.sh {device} {ROOT}/{info["marker"]} {ROOT}/{info["mutex"]} >run.log 2>&1 </dev/null &'
        subprocess.run([*ssh(host,port),cmd],check=True)
        print('Selected',device,info['utc'],flush=True)
        while True:
            transport=shlex.join(ssh(host,port)[:-1])
            cmd=['rsync','-rt','--delay-updates','--exclude=*.part','--exclude=*.mutex','-e',transport,
                 f'root@{host}:{ROOT}/foundation/donor_clock/',str(out)+'/']
            if subprocess.run(cmd).returncode==0:
                script=Path(__file__).with_name('donor_clock.py')
                audit=subprocess.run([sys.executable,str(script),'analyze','--root',str(a.archive)],capture_output=True,text=True)
                if audit.returncode:
                    # Every physical row must reach the archive even when a numerical comparison is rejected.
                    (out/'comparison_attention.txt').write_text(audit.stderr)
                    print(audit.stderr.splitlines()[-1],flush=True)
                elif audit.stdout:
                    print(audit.stdout.strip(),flush=True)
                if (out/'complete').is_file():
                    if audit.returncode:raise RuntimeError('All physical rows archived; common-prefix comparison needs investigation')
                    if json.loads((out/'metrics.json').read_text())['n']!=32:raise ValueError('Incomplete claimed study')
                    return
            time.sleep(35)


if __name__=='__main__':main()
