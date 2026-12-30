"""Archive only published checkpoint bytes and produce per-seed candidate-family receipts on HDD."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE=Path('/media/raghav/HardDrive1/ActionTokenisation/fair_motion')
H=BASE
REMOTE=['bash','sim/recovery_integration_model/remote.sh']


def get(key):
    return subprocess.run(REMOTE+[f'cd /tmp/fair_motion_models && python storage.py {key}'],capture_output=True,check=True).stdout


def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_bytes(data);tmp.replace(p)


def families():
    for seed in (11,22,33):
        for step in (600,2400,9600):
            dest=H/'models'/f'family_{seed}_{step}.json'
            if dest.is_file():continue
            paths=[H/'models'/f'{m}_{seed}_{step}.json'for m in ('fixed','direct','turn','conventional')]
            if not all(p.is_file()for p in paths):continue
            receipts=[json.loads(p.read_text())for p in paths]
            assert len({r['schedule_sha256']for r in receipts})==len({r['initial_state_sha256']for r in receipts})==1
            assert all(r['image_final_sha256']!=r['image_initial_sha256']for r in receipts)
            data={'seed':seed,'steps':step,'sealed_utc':time.time(),'models':{r['mode']:r['weights']for r in receipts},
                  'training_schedule':receipts[0]['schedule_sha256'],'shared_raw_source':receipts[0]['source']['source_rgb_q_action_sha'],
                  'thresholds':{r['mode']:r['calibration']['threshold']for r in receipts}}
            write(dest,(json.dumps(data,indent=2)+'\n').encode())


def run():
    published={}
    while True:
        try:
            all_items=json.loads(get('list'))
            for k,sha in all_items.items():
                if k in published:continue
                p=H/k
                if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
                else:
                    blob=get(k);assert hashlib.sha256(blob).hexdigest()==sha
                    write(p,blob)
                published[k]=sha
                print(k,sha,flush=True)
            families()
            if 'fit.complete' in all_items:
                assert len(list((H/'models').glob('family_*_*.json')))==9
                write(H/'archive_verified.json',(json.dumps(published,indent=2)+'\n').encode())
                return
        except (subprocess.CalledProcessError,OSError,ValueError) as ex:
            print('Retrying original-pod archive',str(ex)[:140],flush=True)
        time.sleep(12)


if __name__=='__main__':run()
