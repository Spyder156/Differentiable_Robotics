"""Deploy five sealed pixel fusion arms after each candidate host's final assigned study."""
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

from dispatch_plan import CANDIDATES, ROOT, available, ssh, sync


def released(donor,plan):
    candidates=[]
    for device,host,port,_,_ in CANDIDATES:
        if device==donor:
            prior,mutex='foundation/redraw_audit/complete','foundation/redraw_audit/run.mutex'
        elif device==plan:
            prior,mutex='plan_native_new/complete','plan_native_new/launch.mutex'
        elif device=='b':
            prior,mutex='plan_native_long/complete','plan_native_long/launch.mutex'
        else:
            continue  # Another 5090 remains reserved for the higher-priority new-instruction controls.
        candidates.append((device,host,port,prior,mutex))
    return candidates


def main():
    p=argparse.ArgumentParser();p.add_argument('foundation',type=Path);p.add_argument('report',type=Path)
    a=p.parse_args();out=a.report/'pixel_native';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assignment=out/'execution_host.json'
    donor=a.foundation/'donor_clock/selected.json';plan=a.report/'plan_native_new/execution_host.json'
    if not assignment.is_file():
        while True:
            candidates=released(json.loads(donor.read_text())['device'] if donor.exists() else None,
                                json.loads(plan.read_text())['device'] if plan.exists() else None)
            with ThreadPoolExecutor(3) as pool:
                ready=list(pool.map(available,candidates))
            if any(ready):break
            time.sleep(30)
        d,h,p0,prior,mutex=candidates[ready.index(True)]
        info=dict(device=d,host=h,port=p0,marker=prior,mutex=mutex,utc=datetime.now(timezone.utc).isoformat())
        tmp=assignment.with_suffix('.part');tmp.write_text(json.dumps(info,indent=2));tmp.replace(assignment)
    info=json.loads(assignment.read_text());h=info['host'];sp=info['port'];remote=ssh(h,sp)
    study=ROOT+'/pixel_native';marker=ROOT+'/'+info['marker'];mutex=ROOT+'/'+info['mutex']
    start=f'cd {ROOT}; nohup bash resource_code/launch_panel.sh {study} {marker} {mutex} 17966 >pixel_native/logs/study.log 2>&1 </dev/null &'
    sync([*remote,start]);print('Pixel native started',info,flush=True)
    transport=shlex.join(remote[:-1])
    while True:
        sync(['rsync','-rt','--delay-updates','--exclude=*.mutex','--exclude=*.part','-e',transport,f'root@{h}:{study}/',str(out)+'/'])
        subprocess.run([sys.executable,str(Path(__file__).with_name('pixel_evidence.py')),str(out),str(a.report/'foundation_clock')],check=True)
        if (out/'complete').is_file():
            if json.loads((out/'outcomes.json').read_text())['n']!=10:raise ValueError('Incomplete final pixel wave')
            return
        time.sleep(35)


if __name__=='__main__':main()
