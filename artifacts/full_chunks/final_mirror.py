"""Close the signed B control archive after the native cutoff without touching other cloud jobs."""
import argparse
from datetime import datetime,timezone
import fcntl
from html.parser import HTMLParser
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zipfile import ZipFile

from appendix import build
from checksums import inventory
from closing import summarize
from expanded_reports import main as expanded
from mirror import address,copy,REMOTE
from monitor import write


class Links(HTMLParser):
    def __init__(self):super().__init__();self.files=[]
    def handle_starttag(self,tag,attrs):
        m=dict(attrs)
        if tag=='a' and m.get('href','').strip() and not m['href'].startswith('#'):self.files.append(m['href'])


def stop_watches(root):
    studies={'artifacts/full_chunks/'+name for name in ['monitor.py','expanded_reports.py','appendix.py','checksums.py','mechanism_figures.py']}
    for f in Path('/proc').glob('[0-9]*'):
        try:v=[b.decode() for b in (f/'cmdline').read_bytes().split(b'\0') if b]
        except (OSError,UnicodeDecodeError):continue
        if v and Path(v[0]).name.startswith('python') and ({str(root),str(root/'analysis')}&set(v)) and (set(v)&studies):os.kill(int(f.name),signal.SIGTERM)


def finish(root,node,key,deadline):
    while time.time()<deadline+2:time.sleep(max(0,min(5,deadline+2-time.time())))
    base=root/'devices/b';area=root/'analysis';dst=root/'native/test'
    with (root/'.mirror.mutex').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stop_watches(root)
        folders=['--include=geometry_s22_*/','--include=geometry_s33_*/','--include=*/rows/','--include=*/traces/',
                 '--include=*/rows/*.json','--include=*/traces/*.npz','--exclude=*']
        copy(f'{address(node)}:{REMOTE}/native/test/',str(base/'test')+'/',node,key,folders)
        copy(f'{address(node)}:{REMOTE}/native/worker_b/',str(base/'worker_b')+'/',node,key,('--exclude=*.part',))
        subprocess.run(['rsync','-rtq','--ignore-existing','--exclude=logs/',str(base/'test')+'/',str(dst)+'/'],check=True)
    expanded(root)
    for label in ('control_pilot','whole_control_s11','whole_control_s11_s22','whole_control_panel'):
        f=area/label
        if (f/'outcomes.json').is_file() and not (f/'destination-first-fork.json').is_file():
            subprocess.run([sys.executable,str(Path(__file__).with_name('destination_fork.py')),str(root),'--cohort',label],check=True)
    inventory(root);summary=summarize(root);write(area/'closing.json',summary);build(area)
    parser=Links();parser.feed((area/'index.html').read_text())
    missing=[n for n in parser.files if not (area/n).is_file()]
    if missing:raise ValueError('Broken local evidence links '+str(missing))
    pack=area/'native-evidence.zip'
    with ZipFile(pack) as z:
        if z.testzip() is not None or not set(parser.files)<=set(z.namelist()):raise ValueError('Portable evidence archive has missing files')
    final=dict(summary=summary,archive_sha256=sha256(pack.read_bytes()).hexdigest(),archive_bytes=pack.stat().st_size,
               raw_inventory=json.loads((area/'native-inventory.json').read_text())['native_row_trace_pairs'],links=len(parser.files))
    write(area/'closure-verified.json',final);print(json.dumps(final),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--worker',required=True);p.add_argument('--key',type=Path,required=True)
    p.add_argument('--deadline',default='2026-12-25T17:30:00+00:00');a=p.parse_args()
    finish(a.root,a.worker,a.key,datetime.fromisoformat(a.deadline).astimezone(timezone.utc).timestamp())
