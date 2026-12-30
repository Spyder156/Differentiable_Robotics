"""Separate source-calibrated physical deployment for genuine terminal-step learned weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np
from dispatch import ROOT,INPUTS,REMOTE,SSH,command,pack
from protocol import digest,record
from fit_dispatch import raw_npz,receive
from whole_grade import trace,comparison,profile


def register():
    out=ROOT/'fullstep';out.mkdir(exist_ok=True)
    cases=json.loads((ROOT.parent/'native/protocol.json').read_text())['final']['cases']
    roster=[dict(tag=t,model=t,case=c,donor=None) for c in cases for t in ('full_direct','full_turn')]
    assert len(roster)==160
    record(out/'roster.json',roster,True)
    record(out/'registration.json',dict(registry=digest(out/'roster.json'),stage=digest(ROOT/'fit_protocol.json'),starts=80,paths=160,
        scope='Primary source validation selected zero updates for both seed11 joint binary clocks. This separate test is registered before acquisition of target branch outcomes. Use their existing full 240-update bytes, derived without target fitting. Change only the scalar native renewal threshold using the original 30 source validation tapes, same 257-quantile procedure. Deploy on the identical original 80 reset states, comparing frozen fixed-ten and both source-selected step-zero clocks as controls. Action generator remains parent fixed_11_2400. Whole task goals and raw paid calls, paired instruction intervals and exact fixed-prefix parity. These supplementary training-step policies were not selected by validation.',
        attribution='For the final joint and unified binary models compute all-sample, source-fit gradients of the actual physical terminal loss, weighted KL and weighted motor distillation separately, preserving absolute norms and alignment. No optimization in this pass. Source variables only.'),True)
    return out


def prepare(out):
    src=ROOT/'models';source=ROOT/'source/release';models=out/'models';models.mkdir(exist_ok=True)
    parent=json.loads((ROOT/'source/source_lock.json').read_text())['actor']
    train=json.loads((src/'weights_lock.json').read_text());raw={}
    for recipe in ('joint_binary','unified_binary'):
        for mode in ('direct','turn'):
            n=f'{recipe}_{mode}_11';m=json.loads((src/(n+'.json')).read_text());assert train['reports'][n]==digest(src/(n+'.json'))
            if recipe=='joint_binary':assert m['selected']==0
            p=src/(n+'.final240.pt');assert digest(p)==m['final240_unrated_sha256']
            raw['full_'+mode if recipe=='joint_binary' else 'audit_unified_'+mode]=p
    inputs={k:(source/k).read_bytes() for k in ('sensor.npz','rewards.npz')}
    for rate in json.loads((source/'rate_tapes.json').read_text()):
        p=ROOT/rate['file'];assert digest(p)==rate['sha256']
        with np.load(p) as z:inputs['rates/'+rate['id']+'.npz']=raw_npz(id=z['case'],front=z['tape_front'],wrist=z['tape_wrist'],
            q=z['q'][:-1],prev=z['prev'],language=z['tape_language'])
    # CPU packet contains original scoped physical source data; final-step parameter bytes are read after these files.
    cfg=dict(files={n:digest(p)for n,p in raw.items()})
    inputs['configuration.json']=json.dumps(cfg).encode()
    code={n:(src/'source'/n).read_bytes()for n in ('pixel_model.py','prior_actor.py','learning.py','calibrate.py','runtime.py','fit_remote.py')}
    code['fullstep_remote.py']=Path(__file__).with_name('fullstep_remote.py').read_bytes()
    remote=REMOTE+'/fullstep';command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(code))
    with (models/'fit.log').open('ab',buffering=0)as log,subprocess.Popen(SSH+[f'cd {remote} && PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u fullstep_remote.py {REMOTE}/motor_{parent[:16]}.pt'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
        packet=pack(inputs);proc.stdin.write(struct.pack('>Q',len(packet)));proc.stdin.write(packet);proc.stdin.flush()
        # Producer acknowledges each output before reading the next 2MB weight. Send remaining input on a separate channel thread.
        import threading
        def write():
            for p in raw.values():
                data=p.read_bytes();proc.stdin.write(struct.pack('>Q',len(data)));proc.stdin.write(data)
            proc.stdin.flush()
        # No asynchronous writes may interleave receipts with raw weights; pass all bytes up front to remote memory.
        write()
        receive(proc,models,{n+s for n in raw for s in ('.json','.pt')})
    docs={k:json.loads((models/(k+'.json')).read_text())for k in ('full_direct','full_turn')}
    record(models/'weights_lock.json',dict(registration=digest(out/'registration.json'),source=digest(src/'weights_lock.json'),parent=parent,
       original=cfg['files'],selected={n:digest(models/(n+'.pt'))for n in docs},rate={n:docs[n]['rate']['threshold']for n in docs},
       source_receipt=digest(source/'verified.json'),calibration_source={n:hashlib.sha256(v).hexdigest()for n,v in code.items()}),True)


def deploy(out,width,port):
    from fullstep_native import run
    while run(out,width,port):pass


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--native',action='store_true')
    p.add_argument('--width',type=int,default=4);p.add_argument('--port',type=int,default=27840);a=p.parse_args();o=register()
    if a.prepare:prepare(o)
    if a.native:deploy(o,a.width,a.port)
