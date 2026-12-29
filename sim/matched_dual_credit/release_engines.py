"""Release only this experiment's stopped collector and its four private native engines."""
import json
import os
from pathlib import Path
import signal
import time

ROOT=Path('/tmp/aktok_matched_dual_credit_extension')
SIM='/tmp/aktok_matched_dual_native/inputs/server.py'

def owned():
    pending=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.joinpath('cwd').resolve()!=ROOT:continue
            cmd=p.joinpath('cmdline').read_bytes().split(b'\0')
            if len(cmd)<2:continue
            if b'collect.py' in cmd and b'--weights' in cmd and b'/tmp/aktok_matched_dual_native/models/fixed_11.pt' in cmd:
                pending.append(int(p.name))
            elif len(cmd)==3 and cmd[1].decode()==SIM:
                env=dict(k.split(b'=',1) for k in p.joinpath('environ').read_bytes().split(b'\0') if b'=' in k)
                if env.get(b'SIM_PORT') in (b'27740',b'27741',b'27742',b'27743'):pending.append(int(p.name))
        except (OSError,ValueError,RuntimeError):continue
    return pending


def main():
    start=time.monotonic();signals=[]
    while owned() and time.monotonic()-start<6:time.sleep(.5)
    for sig in (signal.SIGTERM,signal.SIGKILL):
        pids=owned()
        if not pids:break
        for pid in pids:
            if pid in owned():
                os.kill(pid,sig);signals.append([pid,sig.name])
        time.sleep(1)
    assert not owned(),'Scope-specific native engines still present'
    print(json.dumps(dict(released=True,signals=signals)))

if __name__=='__main__':main()
