"""Admit the exploratory late addition only after all original registrations have durable results."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time

from audit import write
from panels import cohort


def main(a):
    out=a.out
    status=out/'shift_rate_dispatch.json'
    def note(state,**details):
        write(status,dict(state=state,utc=datetime.now(timezone.utc).isoformat(),**details))
    while time.time()<a.last_start:
        existing=cohort(out)
        pending={k:len(v-{p.stem for p in (out/k).glob('*.npz')}) for k,v in existing.items() if not k.startswith('native_rate/stress/')}
        priority=sum(pending.values())
        if not priority and (out/'reserve/joint_release.json').is_file():
            # Acknowledge teardown of independent trainers/renderers before admitting a new service.
            time.sleep(10)
            break
        note('waiting_for_original_registered_work',remaining=priority,latest_start=a.last_start)
        time.sleep(30)
    else:
        note('skipped_due_to_prior_enrollment_or_time',latest_start=a.last_start)
        return
    while time.time()<a.until:
        current=list((out/'native_rate/stress/9600').glob('trials/*/*.npz'))
        if len(current)==96:
            note('complete',trajectories=96)
            return
        if not current and time.time()>=a.last_start:
            note('skipped_due_to_time',latest_start=a.last_start)
            return
        args=[sys.executable,'-u',str(Path(__file__).with_name('transport.py')),'--name','shift_rate','--study','shift_rate',
              '--remote','/tmp/aktok_fair_motion_main','--out',str(out),'--identity',str(a.identity),'--host',a.host,
              '--ssh-port',str(a.ssh_port),'--native-port',str(a.port),'--width',str(a.width),'--until',str(a.until)]
        note('executing',completed=len(current),until=a.until)
        subprocess.run(args)
        time.sleep(5)
    note('deadline',trajectories=len(list((out/'native_rate/stress/9600').glob('trials/*/*.npz'))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--identity',required=True,type=Path);p.add_argument('--host',required=True)
    for field in ('last-start','until','ssh-port','port','width'):
        p.add_argument('--'+field,required=True,type=int)
    main(p.parse_args())
