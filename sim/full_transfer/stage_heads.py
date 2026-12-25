"""Stage exactly the six locked timing heads on the independent evaluation worker."""
import hashlib
import json
from pathlib import Path
import subprocess

SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','16928']
HOST='root@176.124.69.197'
REMOTE='/workspace/aktok/multichunk/full_transfer'


def stage(study):
    source=study/'foundation_clock/heads'
    lock=source/'lock.json'
    if not lock.is_file():return
    receipt=study/'full_transfer/heads_staged.json'
    doc=json.loads(lock.read_text());digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    if receipt.exists():
        if json.loads(receipt.read_text())['lock']!=digest:raise ValueError('Previously staged head lock changed')
        return
    expected={f'{m}_{s}.pt' for m in ('geometry','free') for s in (11,22,33)}
    if set(doc['heads'])!=expected:raise ValueError('Expected six calibrated learned heads')
    files=[]
    for name in sorted(expected):
        file=source/name
        if not file.is_file():return
        if hashlib.sha256(file.read_bytes()).hexdigest()!=doc['heads'][name]['sha256']:raise ValueError('Invalid source weights')
        files.append(str(file))
    subprocess.run([*SSH,HOST,'mkdir -p '+REMOTE+'/heads.stage'],check=True,timeout=30)
    subprocess.run(['rsync','-tq','-e',' '.join(SSH),*files,str(lock),HOST+':'+REMOTE+'/heads.stage/'],check=True,timeout=90)
    command=f'cd {REMOTE} && if test -d heads; then cmp heads/lock.json heads.stage/lock.json; else mv -T heads.stage heads; fi'
    subprocess.run([*SSH,HOST,command],check=True,timeout=30)
    receipt.write_text(json.dumps(dict(lock=digest,heads=sorted(expected)),indent=2))
