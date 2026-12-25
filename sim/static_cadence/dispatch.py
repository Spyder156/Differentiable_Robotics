"""Distribute disjoint, source-frozen cadence shards after the signed priority jobs on each worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

from register import register,references
from score import score

DEVICES=[('149.36.1.7',24387),('149.36.0.171',23063),('176.124.69.197',16928)]
END=datetime.fromisoformat('2026-12-25T17:37:00+00:00').timestamp()
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key')]
DST='/workspace/aktok/multichunk/static_cadence'


def shell(i,cmd):
    host,port=DEVICES[i]
    subprocess.run([*SSH,'-p',str(port),'root@'+host,cmd],check=True,timeout=45)


def sync(i,files,remote,upload=True):
    host,port=DEVICES[i];dest=f'root@{host}:{DST}/{remote}'
    args=['rsync','-rtq','--delay-updates','--safe-links','--exclude=*.part','--timeout=40','-e',' '.join(SSH+['-p',str(port)])]
    args+=([*map(str,files),dest] if upload else [dest,str(files[0])+'/'])
    subprocess.run(args,check=True,timeout=150)


def worker(study,i):
    root=study/'static_cadence'
    spec=json.loads((root/'protocol.json').read_text())
    expected=[root/'native'/f't{r["task"]:02d}_i17_first{d}.npz'
              for r in spec['cases'] if r['shard']==i for d in spec['modes']]
    if all(p.is_file() for p in expected):return
    shell(i,f'mkdir -p {DST}/code {DST}/logs {DST}/native')
    sync(i,[str(root/'code')+'/'],'code/')
    sync(i,[root/'protocol.json'],'')
    shell(i,f'cd {DST}; nohup bash code/launch.sh {i} </dev/null >logs/shard-{i}.log 2>&1 &')
    sent=False
    while time.time()<END:
        try:
            if (root/'reference.json').exists() and not sent:
                sync(i,[root/'reference.json'],'');sent=True
            sync(i,[root/'native'],'native/',False)
            status=root/('worker'+str(i));status.mkdir(exist_ok=True)
            sync(i,[status],'logs/',False)
            if all(p.is_file() for p in expected):return
        except (subprocess.SubprocessError,OSError) as e:print('worker',i,type(e).__name__,flush=True)
        time.sleep(37)


def main(study):
    register(study);root=study/'static_cadence';code=root/'code';code.mkdir(exist_ok=True);(root/'native').mkdir(exist_ok=True)
    for n in ('run.py','launch.sh','README.md'):shutil.copyfile(Path(__file__).with_name(n),code/n)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(worker,study,i) for i in range(3)]
        while time.time()<END:
            references(study);score(study)
            for job in jobs:
                if job.done() and job.exception():raise job.exception()
            if all(x.done() for x in jobs):break
            time.sleep(30)
        score(study)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();main(a.study)
