"""Pause our two native rate clients after all live rows, immediately before the next donor wave."""
import argparse
import ctypes
import datetime
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import time


def boundary(root):
    group=root/'native_rate/final/9600';locks=group/'locks';lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK);assert fd>=0
    wd=lib.inotify_add_watch(fd,os.fsencode(locks),0x00000100|0x00000080);assert wd>=0
    expected={'turn_11_donor.json.native_rate.part','turn_11_donor.json'}
    try:
        while True:
            if not select.select([fd],[],[],30)[0]:continue
            raw=os.read(fd,65536);off=0
            while off<len(raw):
                _,_,_,size=struct.unpack_from('iIII',raw,off);name=raw[off+16:off+16+size].split(b'\0',1)[0].decode();off+=16+size
                if name not in expected:continue
                totals={m:len(list((group/'trials'/m).glob('*.npz')))for m in ['turn_11_live','direct_11_live','turn_11_donor']}
                if totals['turn_11_live']==totals['direct_11_live']==80 and totals['turn_11_donor']>=16:return totals,name
    finally:os.close(fd)


def run(a):
    n,name=boundary(a.root);subprocess.run(['systemctl','--user','stop','aktok-fair-native-online-rate'],check=True)
    ssh=['ssh','-o','BatchMode=yes','-i',str(a.key),'-p',str(a.port),a.host];remote='''python - <<'PYREMOTE'
import os,signal,subprocess,time
from pathlib import Path
found=subprocess.run(['pgrep','-f',r'^python -u code/native_rate.py --root \\. --name native_rate --study native_rate '],capture_output=True,text=True)
for token in found.stdout.split():
 pid=int(token);p=Path('/proc')/token
 if os.path.realpath(p/'cwd')=='/tmp/aktok_fair_motion_main':
  os.kill(pid,signal.SIGINT)
  for i in range(100):
   if not p.exists():break
   time.sleep(.1)
print('closed native rate owner')
PYREMOTE'''
    subprocess.run(ssh+[remote],check=True)
    out=a.root/'engine_release_rate.json';out.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        archive=n,observed_lock_event=name,ports=[27826,27827],purpose='Free working memory for the intact full-width source fit. Retain every enrolled remaining donor case.'),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--host');p.add_argument('--key',type=Path);p.add_argument('--port',type=int)
    run(p.parse_args())
