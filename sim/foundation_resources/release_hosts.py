"""Publish one per-device handover after every assigned physical GPU task has exited."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time

from dispatch_plan import CANDIDATES, ROOT, available, ssh


def main():
    p=argparse.ArgumentParser();p.add_argument('foundation',type=Path);p.add_argument('report',type=Path)
    a=p.parse_args()
    folder=a.foundation/'resource_release';folder.mkdir(exist_ok=True)
    lock=(folder/'.execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=[a.foundation/'donor_clock/selected.json',a.report/'plan_native_new/execution_host.json',
             a.report/'pixel_native/execution_host.json']
    while not all(path.is_file() for path in sources):time.sleep(20)
    donor,plan,pixel=[json.loads(p.read_text())['device'] for p in sources]
    remaining={}
    for dev,h,port,_,_ in CANDIDATES:
        if dev==pixel:marker,mutex='pixel_native/complete','pixel_native/launch.mutex'
        elif dev==donor:marker,mutex='foundation/redraw_audit/complete','foundation/redraw_audit/run.mutex'
        elif dev==plan:marker,mutex='plan_native_new/complete','plan_native_new/launch.mutex'
        elif dev=='b':marker,mutex='plan_native_long/complete','plan_native_long/launch.mutex'
        else:raise ValueError('Missing owner for '+dev)
        remaining[dev]=(dev,h,port,marker,mutex)
    while remaining:
        keys=list(remaining)
        with ThreadPoolExecutor(3) as pool:ready=list(pool.map(available,[remaining[d] for d in keys]))
        for dev,ok in zip(keys,ready):
            if not ok:continue
            _,h,port,marker,mutex=remaining[dev]
            receipt=dict(device=dev,previous_completion=marker,previous_mutex=mutex,
                         utc=datetime.now(timezone.utc).isoformat(),donor=donor,novel_plan=plan,pixel=pixel)
            payload=json.dumps(receipt,indent=2)
            cmd=f'cd {ROOT}/foundation; if [ ! -s native_secondary_released.json ]; then cat >native_secondary_released.part && mv native_secondary_released.part native_secondary_released.json; fi'
            subprocess.run([*ssh(h,port),cmd],input=payload.encode(),check=True)
            dest=folder/(dev+'.json');dest.write_text(payload)
            print('Handover',dev,receipt['utc'],marker,flush=True)
            del remaining[dev]
        if remaining:time.sleep(25)


if __name__=='__main__':main()
