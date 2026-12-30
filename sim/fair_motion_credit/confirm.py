"""Reserve and verify a single-use prospective comparison of the new on-policy supervision."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np
from dispatch import ROOT,INPUTS,REMOTE,SSH,command,pack
from protocol import SUITES,digest,record
from whole_grade import trace,comparison,profile

ARMS=('fixed10','initial_direct','initial_turn','masked_direct','new_return_direct','masked_turn','new_return_turn')


def register():
    out=ROOT/'onpolicy/confirmation';out.mkdir(exist_ok=True,parents=True)
    cases=[]
    for task in (0,4):
        for suite in SUITES:
            for layout in (13,47):cases.append(dict(id=f'{suite}_t{task:02d}_i{layout:02d}_nominal',suite=suite,task=task,init=layout,
                exposure='heldout_long' if suite=='10' else 'familiar',dy=0.,disturbance='nominal'))
    roster=[dict(tag=arm,model=arm,case=c,donor=None)for arm in ARMS for c in cases]
    record(out/'roster.json',roster,True)
    spec=dict(n=112,starts=16,tasks=8,roster=digest(out/'roster.json'),onpolicy_source_registration=digest(ROOT/'onpolicy/registration.json'),
        grouping='All four LIBERO suites; canonical task indices 0 and 4; both reserved layouts13/47. Each of 16 native states runs the identical seven conditions on original A. No disruption, hidden predicate, extra demonstrations, target-based thresholding or post-hoc case substitution.',
        primary='For each clock type separately compare seed11 with actual new on-policy credit versus identical optimizer exposure masking only the new reward. Report gains/losses, full goals, paid queries, occupied physical controls and paired instruction-bootstrap interval. All 16, heldout long 4 and familiar12 separately. Also compare original source-only stage1 and fixed-ten common motor. Actual motor remains the same fixed_11_2400 throughout, except the chosen renewal schedule.',
        gate='Do not launch until root approves the exact final readiness receipt binding both on-policy fit/input hashes and original source-trained clock weights. Once used, these starts may not be selected on nor used for returning to model selection. Additional reserved studies need separately frozen source-only criteria and scope.')
    record(out/'registration.json',spec,True)
    return out


def ready(out):
    old=ROOT/'models';new=ROOT/'onpolicy/models'
    a=json.loads((old/'weights_lock.json').read_text());b=json.loads((new/'weights_lock.json').read_text())
    base=json.loads((ROOT/'source/source_lock.json').read_text())['actor']
    assets={n:((old if n.startswith('initial')else new)/
        ((f"joint_binary_{n.split('_')[-1]}_11" if n.startswith('initial')else n+'_11')+'.pt')) for n in ARMS if n!='fixed10'}
    thresholds={}
    for n,p in assets.items():
        import torch
        assert digest(p)==(a['models']if n.startswith('initial')else b['checkpoints'])[p.stem]
        report=p.with_suffix('.json')
        meta=json.loads(report.read_text())
        state=torch.load(p,map_location='cpu',weights_only=True)['state']
        threshold=float(state['threshold'])
        assert threshold==meta['rate']['threshold']
        thresholds[n]=dict(threshold=threshold,selected_updates=meta['selected'],source_calls=meta['rate']['calls'],
                           source_fixed_calls=meta['rate']['fixed10'],source_controls=meta['rate']['steps'],receipt=digest(report))
    code={n:(ROOT/'source/producer'/n).read_bytes()for n in ('pixel_model.py','prior_actor.py','collect.py')}
    for n in ('whole.py','runtime.py'):code[n]=Path(__file__).with_name(n).read_bytes()
    lock=out/'ready.json';record(lock,dict(parent=base,assets={n:digest(p)for n,p in assets.items()},thresholds=thresholds,old_input=digest(old/'input_lock.json'),
        new_input=digest(new/'input_lock.json'),new_weights=digest(new/'weights_lock.json'),old_weights=digest(old/'weights_lock.json'),
        registration=digest(out/'registration.json'),code={n:hashlib.sha256(v).hexdigest()for n,v in code.items()}),True)
    print(lock,digest(lock),flush=True)
    return lock,assets,code


def launch(out,approved,width,port):
    lock,assets,code=ready(out);sha=digest(lock);assert approved==sha,'Requires explicit confirmation for this exact signed roster and model set'
    original=json.loads(lock.read_text())
    record(out/'authorized.json',dict(ready_sha256=approved),True)
    roster=json.loads((out/'roster.json').read_text())
    def key(j):return j['tag']+'/'+j['case']['id']+'.npz'
    todo=[j for j in roster if not(out/key(j)).exists()];remote=REMOTE+'/confirm'
    if not todo:return
    command(f'mkdir -p {remote} && tar -xf - -C {remote}',input=pack(code))
    allow={key(j)for j in todo};conf=dict(jobs=todo,models=original['assets'],lock=sha)
    with (out/'native.log').open('ab',buffering=0)as log,subprocess.Popen(SSH+[f'cd {remote} && export PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && python -u whole.py --width {width} --port {port} --inputs {INPUTS} --parent {REMOTE}/motor_{original["parent"][:16]}.pt'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as p:
        p.stdin.write((json.dumps(conf)+'\n').encode())
        for n,path in assets.items():
            data=path.read_bytes();p.stdin.write(struct.pack('>Q',len(data)));p.stdin.write(data)
        p.stdin.flush()
        while line:=p.stdout.readline():
            msg=json.loads(line);k=msg['name'];assert k in allow and 0<msg['size']<60_000_000
            data=p.stdout.read(msg['size']);assert len(data)==msg['size'] and hashlib.sha256(data).hexdigest()==msg['sha']
            z=out/k;z.parent.mkdir(exist_ok=True);tmp=z.with_suffix('.part')
            with tmp.open('wb')as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
            tmp.replace(z)
            with(out/'transport.jsonl').open('a')as logbook:logbook.write(json.dumps(msg)+'\n')
            allow.remove(k);p.stdin.write((msg['sha']+'\n').encode());p.stdin.flush()
        status=p.wait()
        if status:raise RuntimeError(f"Native confirmation process exited with status {status}")
        assert not allow


def grade(out):
    roster=json.loads((out/'roster.json').read_text());lock=digest(out/'ready.json')
    received={r['name']:r for r in (json.loads(l)for l in (out/'transport.jsonl').read_text().splitlines())}
    grouped={t:{}for t in ARMS}
    for j in roster:
        id=j['case']['id'];t=j['tag'];key=t+'/'+id+'.npz'
        rec=trace(out/key,j,lock);assert rec['pub']==received[key]['sha']
        grouped[t][id]=rec
    result={}
    for t,cmp in [('new_return_direct','masked_direct'),('new_return_turn','masked_turn'),('initial_turn','initial_direct'),
                  ('new_return_turn','new_return_direct')]+[(t,'fixed10')for t in ARMS[1:]]:
        result[t+'_vs_'+cmp]={}
        for k,ids in [('all',list(grouped[t])),('familiar',[id for id in grouped[t]if not id.startswith('10_')]),
                      ('long',[id for id in grouped[t]if id.startswith('10_')])]:
            result[t+'_vs_'+cmp][k]=comparison(grouped[t],grouped[cmp],ids)
    record(out/'summary.json',dict(complete=112,lock=lock,arms={k:profile(list(rs.values()))for k,rs in grouped.items()},comparisons=result,
        evidence=digest(out/'transport.jsonl')))
    from reserved_equivalence import audit
    audit(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ready',action='store_true');p.add_argument('--authorized-checksum');p.add_argument('--authorize-only');p.add_argument('--grade',action='store_true')
    p.add_argument('--port',type=int,default=27840);p.add_argument('--width',type=int,default=3);a=p.parse_args();o=register()
    if a.ready:ready(o)
    if a.authorize_only:
        marker,_,_=ready(o);assert digest(marker)==a.authorize_only
        record(o/'approval.json',dict(ready_sha256=a.authorize_only),True)
    if a.authorized_checksum:launch(o,a.authorized_checksum,a.width,a.port);grade(o)
    if a.grade:grade(o)
    if a.grade or a.authorized_checksum:
        from prefix_audit import audit
        audit(o)
