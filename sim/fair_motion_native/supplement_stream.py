"""Mirror each registered supplementary checkpoint into anonymous RAM on the existing private worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from availability import capacity


CONFIG={'bridge':('bridge',2400,('fixed','direct','turn')),'intact':('intact',2400,('fixed','direct','turn')),'literal':('curvature',9600,('magnitude','magnitude_stop'))}


def stream(inp,out,count):
    checksum=hashlib.sha256()
    while count:
        data=inp.read(min(count,1<<20))
        if not data:raise EOFError
        out.write(data);checksum.update(data);count-=len(data)
    out.flush();return checksum.hexdigest()


def receive(root,until):
    handles=[]
    for line in sys.stdin.buffer:
        r=json.loads(line)
        if r.get('finished'):break
        name=r['name'];assert Path(name).name==name and name.endswith(('.pt','.json'))
        destination=root/name;tmp=destination.with_suffix('.staging');tmp.unlink(missing_ok=True)
        if name.endswith('.pt'):
            if not capacity(r['size'] + 2_000_000_000,until):raise TimeoutError('headroom for checkpoint')
            fd=os.memfd_create('fair-native-secondary-weight');handles.append(fd)
            with os.fdopen(os.dup(fd),'wb') as out:h=stream(sys.stdin.buffer,out,r['size'])
            os.fchmod(fd,0o400);tmp.symlink_to(f'/proc/{os.getpid()}/fd/{fd}')
        else:
            with tmp.open('wb') as out:h=stream(sys.stdin.buffer,out,r['size'])
        assert h==r['sha256'];tmp.replace(destination);print(h,flush=True)
    while time.time()<until:time.sleep(min(20,max(.1,until-time.time())))


def send(a):
    source,steps,modes=CONFIG[a.study];folder=a.root/source/'models'
    ssh=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=15','-i',str(a.identity),'-p',str(a.ssh_port),a.host]
    proc=subprocess.Popen(ssh+[f'cd {shlex.quote(a.remote)} && python code/supplement_stream.py receive --root models/{a.study} --until {a.until}'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    done=set()
    def publish(p,h=None):
        if h is None:h=hashlib.sha256(p.read_bytes()).hexdigest()
        proc.stdin.write((json.dumps(dict(name=p.name,size=p.stat().st_size,sha256=h))+'\n').encode())
        with p.open('rb') as inp:assert stream(inp,proc.stdin,p.stat().st_size)==h
        assert proc.stdout.readline().strip().decode()==h;print(p.name,h,flush=True)
    try:
        while time.time()<a.until:
            for mode in modes:
                stem=f'{mode}_11_{steps}';rc=folder/(stem+'.json');wt=folder/(stem+'.pt')
                if mode in done or not rc.is_file() or not wt.is_file():continue
                meta=json.loads(rc.read_text());publish(wt,meta['weights']);publish(rc);done.add(mode)
            family=folder/f'family_11_{steps}.json'
            if len(done)==len(modes) and family.exists():publish(family);break
            time.sleep(6)
        proc.stdin.write(b'{"finished":true}\n');proc.stdin.flush();proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('supplementary holder exited abnormally')
    finally:
        if proc.poll() is None:proc.terminate()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--root',type=Path,required=True);p.add_argument('--until',type=int,required=True)
    p.add_argument('--study',choices=CONFIG);p.add_argument('--remote');p.add_argument('--host');p.add_argument('--identity',type=Path);p.add_argument('--ssh-port',type=int)
    a=p.parse_args();receive(a.root,a.until) if a.mode=='receive' else send(a)
