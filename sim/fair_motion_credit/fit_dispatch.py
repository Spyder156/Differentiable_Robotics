"""Seal and stream only registered source histories, labels, and validation sensor tapes."""
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import numpy as np
from dispatch import ROOT,REMOTE,REPO,SSH,command,pack
from protocol import digest,record

CODE=('learning','calibrate','fit_remote','runtime')
MODES=('direct','turn')
RECIPES=('joint_binary','readout_binary','joint_speed','unified_binary')
SEEDS=(11,22,33)


def raw_npz(**fields):
    b=io.BytesIO();np.savez_compressed(b,**fields);return b.getvalue()


def receive(proc,directory,allowed):
    while header:=proc.stdout.readline():
        item=json.loads(header);name=item['name']
        assert name in allowed and 0<item['size']<90_000_000
        data=proc.stdout.read(item['size'])
        assert len(data)==item['size'] and hashlib.sha256(data).hexdigest()==item['sha']
        target=directory/name;tmp=directory/(name+'.partial')
        with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        tmp.replace(target)
        proc.stdin.write((item['sha']+'\n').encode());proc.stdin.flush()
    if proc.wait():raise RuntimeError('See remote fit log')


def deploy():
    out=ROOT/'models';out.mkdir(exist_ok=True)
    release=ROOT/'source/release';source=json.loads((release/'verified.json').read_text())
    assert source['configured']==source['pairs']==270
    for key,sha in source['files'].items():assert digest(release/key)==sha
    names=[f'{r}_{m}_{s}' for r in RECIPES for s in SEEDS for m in MODES]
    prior={}
    for n in names:
        rec=out/(n+'.json')
        if not rec.exists():continue
        row=json.loads(rec.read_text())
        assert digest(out/(n+'.pt'))==row['sha256'] and digest(out/(n+'.final240.pt'))==row['final240_unrated_sha256']
        prior[n]=row
    parent=json.loads((ROOT/'source/source_lock.json').read_text())['actor']
    config=dict(source_receipt=digest(release/'verified.json'),protocol=digest(ROOT/'protocol.json'),parent=parent,resume=sorted(prior))
    code={n+'.py':(Path(__file__).parent/(n+'.py')).read_bytes() for n in CODE}
    for n in ('pixel_model','prior_actor'):code[n+'.py']=(ROOT/'source/producer'/(n+'.py')).read_bytes()
    inputs={'sensor.npz':(release/'sensor.npz').read_bytes(),'rewards.npz':(release/'rewards.npz').read_bytes()}
    for rate in json.loads((release/'rate_tapes.json').read_text()):
        path=ROOT/rate['file'];assert digest(path)==rate['sha256']
        with np.load(path) as z:
            assert str(z['suite'])!='10' and int(z['layout'])==7
            inputs['rates/'+rate['id']+'.npz']=raw_npz(id=z['case'],front=z['tape_front'],wrist=z['tape_wrist'],q=z['q'][:-1],
                                                     prev=z['prev'],language=z['tape_language'])
    assert len(inputs)==32
    src=out/'source';src.mkdir(exist_ok=True)
    for k,v in code.items():
        p=src/k
        if p.exists():assert digest(p)==hashlib.sha256(v).hexdigest()
        else:p.write_bytes(v)
    input_hash={k:hashlib.sha256(v).hexdigest() for k,v in inputs.items()}
    record(out/'input_lock.json',dict(parent=parent,protocol=config['protocol'],source_receipt=config['source_receipt'],source_inputs=input_hash,
        fit_protocol=digest(Path(__file__).with_name('fit_protocol.json')),source={k:hashlib.sha256(v).hexdigest() for k,v in code.items()}),True)
    inputs['configuration.json']=json.dumps(config).encode()
    remote=REMOTE+'/fit'
    command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(code))
    allow={name+s for name in names for s in ('.pt','.json','.final240.pt')}
    with (out/'fit.log').open('ab',buffering=0) as log,subprocess.Popen(SSH+[f'cd {remote} && PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u fit_remote.py {REMOTE}/motor_{parent[:16]}.pt'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as proc:
        packet=pack(inputs);proc.stdin.write(struct.pack('>Q',len(packet)));proc.stdin.write(packet);proc.stdin.flush()
        receive(proc,out,allow)
    receipts={n:json.loads((out/(n+'.json')).read_text()) for n in names}
    assert all(v['sha256']==digest(out/(n+'.pt')) for n,v in receipts.items())
    for seed in SEEDS:
        assert len({v['stream'] for v in receipts.values() if v['seed']==seed})==1
    record(out/'weights_lock.json',dict(input_lock=digest(out/'input_lock.json'),models={n:v['sha256'] for n,v in receipts.items()},
        reports={n:digest(out/(n+'.json')) for n in receipts}),True)
    print('Verified 24 native-return fits',flush=True)

if __name__=='__main__':deploy()
