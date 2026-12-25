"""Run the registered shared-prefix cohort once, on the first free verified study worker."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

from prefix_registration import select
from prefix_summary import run as summarize

from datetime import datetime
END=datetime.fromisoformat('2026-12-25T17:37:00+00:00').timestamp()
DEVICES=[('149.36.1.7',24387),('149.36.0.171',23063),('176.124.69.197',16928)]
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key')]
REMOTE='/workspace/aktok/multichunk/shared_prefix'


def call(i,cmd,check=True):
    host,port=DEVICES[i]
    return subprocess.run([*SSH,'-p',str(port),'root@'+host,cmd],check=check,capture_output=True,timeout=35)


def transfer(i,args):
    host,port=DEVICES[i]
    subprocess.run(['rsync','-rtq','--safe-links','--delay-updates','--timeout=40','--exclude=*.part','-e',' '.join(SSH+['-p',str(port)]),*args],check=True,timeout=150)


def main(study):
    root=study/'shared_prefix'
    shutil.copyfile(Path(__file__).with_name('shared_launch.sh'),root/'code/shared_launch.sh')
    assn=root/'device.json'
    while time.time()<END:
        try:
            primary=study/'full_transfer/combined.json'
            if primary.exists() and json.loads(primary.read_text())['paired_starts']==144:
                if not assn.exists():
                    select(study)
                    if not json.loads((root/'selection.json').read_text())['rows']:
                        summarize(study);return
                    # The second worker is reserved for the independently registered
                    # replacement-plan study after its constant-cadence shard.
                    for i in (0,2):
                        cadence='/workspace/aktok/multichunk/static_cadence'
                        ready=call(i,f'test -s {cadence}/shard-{i}.complete && flock -n {cadence}/shard-{i}.mutex true',False)
                        if ready.returncode:continue
                        call(i,f'mkdir -p {REMOTE}/logs {REMOTE}/native')
                        host,port=DEVICES[i]
                        transfer(i,[str(root)+'/',f'root@{host}:{REMOTE}/'])
                        call(i,f'cd {REMOTE}; nohup bash code/shared_launch.sh </dev/null >logs/study.log 2>&1 &')
                        assn.write_text(json.dumps(dict(shard=i,host=host,port=port),indent=2))
                        break
                if assn.exists():
                    d=json.loads(assn.read_text());i=d['shard'];host=d['host']
                    transfer(i,[f'root@{host}:{REMOTE}/',str(root)+'/'])
                    summarize(study)
                    result=json.loads((root/'results.json').read_text())
                    if result['completed']==result['assigned']:return
        except (OSError,subprocess.SubprocessError) as e:print(type(e).__name__,str(e),flush=True)
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();main(a.study)
