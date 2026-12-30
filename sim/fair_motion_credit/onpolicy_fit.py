"""Fit and lock the on-policy comparisons on the prepared RunPod, with source observations only."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import numpy as np
from dispatch import ROOT,REMOTE,SSH,command,pack
from fit_dispatch import raw_npz,receive
from protocol import digest,record


def main():
    base=ROOT/'onpolicy';models=base/'models';models.mkdir(exist_ok=True)
    new=base/'release';old=ROOT/'source/release'
    for f in (old,new):
        r=json.loads((f/'verified.json').read_text())
        for k in ('sensor.npz','rewards.npz'):assert r['files'][k]==digest(f/k)
    code={n:(ROOT/'source/producer'/n).read_bytes() for n in ('pixel_model.py','prior_actor.py')}
    for n in ('runtime.py','calibrate.py','learning.py','fit_remote.py'):code[n]=(ROOT/'models/source'/n).read_bytes()
    code['onpolicy_train.py']=Path(__file__).with_name('onpolicy_train.py').read_bytes()
    inputs={name:(directory/file).read_bytes() for directory,prefix in ((old,'old'),(new,'new')) for file,name in
            [('sensor.npz',prefix+'.npz'),('rewards.npz',prefix+'_reward.npz')]}
    parent=json.loads((ROOT/'source/source_lock.json').read_text())['actor']
    for rate in json.loads((old/'rate_tapes.json').read_text()):
        p=ROOT/rate['file'];assert digest(p)==rate['sha256']
        with np.load(p) as z:inputs['rates/'+rate['id']+'.npz']=raw_npz(id=z['case'],front=z['tape_front'],wrist=z['tape_wrist'],
                     q=z['q'][:-1],prev=z['prev'],language=z['tape_language'])
    names=[]
    for seed in (11,22,33):
        for mode in ('direct','turn'):
            p=ROOT/'models'/f'joint_binary_{mode}_{seed}.pt';inputs[f'{mode}_{seed}.pt']=p.read_bytes()
            names.extend(f'{c}_{mode}_{seed}' for c in ('new_return','masked'))
    lock=models/'input_lock.json'
    record(lock,dict(inputs={k:hashlib.sha256(v).hexdigest() for k,v in inputs.items()},code={k:hashlib.sha256(v).hexdigest() for k,v in code.items()},
        parent=parent,old_receipt=digest(old/'verified.json'),new_receipt=digest(new/'verified.json'),registration=digest(base/'registration.json')),True)
    resume=[]
    for n in names:
        receipt=models/(n+'.json')
        if receipt.is_file():
            assert json.loads(receipt.read_text())['sha256']==digest(models/(n+'.pt'));resume.append(n)
    inputs['configuration.json']=json.dumps(dict(input_sha=digest(lock),resume=resume)).encode()
    loc=REMOTE+'/onfit';command(f'mkdir -p {loc} && tar -xf - -C {loc}',input=pack(code))
    with (models/'fit.log').open('ab',buffering=0) as log,subprocess.Popen(SSH+[f'cd {loc} && PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u onpolicy_train.py {REMOTE}/motor_{parent[:16]}.pt'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as proc:
        packet=pack(inputs);proc.stdin.write(struct.pack('>Q',len(packet)));proc.stdin.write(packet);proc.stdin.flush()
        receive(proc,models,{n+s for n in names for s in ('.pt','.json')})
    receipts={n:json.loads((models/(n+'.json')).read_text()) for n in names}
    for seed in (11,22,33):assert len({v['stream'] for v in receipts.values() if v['seed']==seed})==1
    record(models/'weights_lock.json',dict(parent=parent,inputs=digest(lock),checkpoints={n:v['sha256']for n,v in receipts.items()},
                                         receipts={n:digest(models/(n+'.json')) for n in names}),True)
    print(models/'weights_lock.json')
if __name__=='__main__':main()
