"""Run the sealed camera study on the first donor-selected worker after its donor study releases."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import subprocess
import time

R='/workspace/aktok/multichunk/foundation'


def main(archive,donor):
    selected=donor/'selected.json'
    while not selected.exists():time.sleep(30)
    h=json.loads(selected.read_text());key=Path.home()/'.runpod/ssh/runpodctl-ssh-key'
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-i',str(key),'-p',str(h['port'])]
    host='root@'+h['host'];dest=R+'/fast_camera';shell=shlex.join(ssh)
    def run(command,check=True):return subprocess.run([*ssh,host,command],check=check)
    assignment=archive/'native_host.json';assignment.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),source='Only the previously released donor-selected worker',device=h['device'],port=h['port']),indent=2))
    run('mkdir -p '+dest)
    subprocess.run(['rsync','-rt','--delay-updates','--exclude=native/','--exclude=logs/','--exclude=complete','--exclude=*.log',
                    '-e',shell,str(archive)+'/',host+':'+dest+'/'],check=True)
    print('Staged sealed camera study on donor-selected worker',h['device'],flush=True)
    while run('test -s '+R+'/donor_clock/complete',check=False).returncode:time.sleep(25)
    run(f'cd {dest} && (nohup bash launch_native.sh >run.log 2>&1 </dev/null &)')
    print('Launched after donor completion',datetime.now(timezone.utc).isoformat(),flush=True)
    while True:
        status=subprocess.run(['rsync','-rt','--delay-updates','--exclude=*.part','--exclude=*.mutex','-e',shell,host+':'+dest+'/',str(archive)+'/'])
        if status.returncode==0 and (archive/'complete').exists():
            receipts=list((archive/'native').glob('*.json'))
            if len(receipts)!=30:raise RuntimeError('Native panel completion marker incomplete')
            print('Mirrored all 30 native outcomes',flush=True);return
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('donor',type=Path);args=p.parse_args();main(args.archive,args.donor)

