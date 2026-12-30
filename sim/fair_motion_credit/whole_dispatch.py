"""Archive free-running native whole-policy trials and deterministic source renewal controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np
from protocol import ROOT,digest,record,WAVES
from dispatch import REPO,REMOTE,INPUTS,SSH,command,pack


def jobs(root):
    cases=json.loads((root.parent/'native/protocol.json').read_text())['final']['cases']
    assert len(cases)==80 and {r['init'] for r in cases}=={18,34}
    def select(name,case):
        seed=int.from_bytes(hashlib.sha256(('credit source validation duration donor/'+name+'/'+case['id']).encode()).digest()[:8],'big')
        rates=json.loads((root/'models'/(name+'.json')).read_text())['rate']['episodes']
        rates=[r for r in rates if len(r['intervals'])]
        donor=rates[seed%len(rates)];p=donor['intervals'];offset=seed//len(rates)%len(p)
        return p[offset:]+p[:offset],donor['id']
    groups=[['fixed10','joint_binary_direct_11','joint_binary_turn_11']]
    groups+= [[f'joint_binary_{mode}_{s}' for mode in ('direct','turn')] for s in (22,33)]
    groups+= [[f'joint_binary_{m}_11_donor' for m in ('direct','turn')]]
    groups+= [[f'{r}_{m}_11' for m in ('direct','turn')] for r in ('readout_binary','unified_binary')]
    enrolled=[]
    for group in groups:
        for ids in WAVES:
            for tag in group:
                name=tag.removesuffix('_donor')
                for case in cases:
                    if case['task'] not in ids:continue
                    pattern,source=select(name,case) if tag.endswith('_donor') else (None,None)
                    enrolled.append(dict(tag=tag,model=name,case=case,donor=pattern,donor_source=source))
    return enrolled


def maybe_confirmation(a):
    from confirm import launch,grade,ready
    from prefix_audit import audit
    target=ROOT/'onpolicy/confirmation';approve=target/'approval.json'
    if approve.is_file() and not (target/'summary.json').exists():
        h=json.loads(approve.read_text())['ready_sha256']
        launch(target,h,a.width,a.port)
        grade(target);audit(target)


def run(a):
    if a.stage=='remaining':maybe_confirmation(a)
    root=ROOT;out=root/'native';out.mkdir(exist_ok=True)
    shape=jobs(root);weights=json.loads((root/'models/weights_lock.json').read_text())
    names={j['model'] for j in shape if j['model']!='fixed10'}
    fixed=json.loads((root/'source/source_lock.json').read_text())['actor']
    code={p:(root/'source/producer'/p).read_bytes() for p in ('collect.py','pixel_model.py','prior_actor.py')}
    for p in ('whole.py','runtime.py'):code[p]=(Path(__file__).parent/p).read_bytes()
    record(out/'roster.json',shape,True)
    models={k:weights['models'][k] for k in sorted(names)}
    lock=out/'deployment_lock.json'
    record(lock,dict(roster=digest(out/'roster.json'),models=models,fixed=fixed,input_lock=digest(root/'models/input_lock.json'),
                     code={k:hashlib.sha256(v).hexdigest() for k,v in code.items()}),True)
    sub=REMOTE+'/whole';command(f'mkdir -p {sub} && tar -xf - -C {sub}',input=pack(code))
    known={str(p.relative_to(out)) for p in out.glob('*/*.npz')}
    def key(j):return j['tag']+'/'+j['case']['id']+'.npz'
    primary11={'fixed10','joint_binary_turn_11','joint_binary_direct_11'}
    roster=[j for j in shape if a.stage=='all' or ((j['tag'] in primary11)==(a.stage=='seed11'))]
    pending=[j for j in roster if key(j) not in known][:80]
    permitted={key(j) for j in pending}
    if not pending:return
    transfer(out,root/'models',sub,lock,models,fixed,pending,a.width,a.port)
    return True


def transfer(out,weightsdir,sub,lock,models,fixed,pending,width,port,limit_seconds=None):
    permitted={j['tag']+'/'+j['case']['id']+'.npz' for j in pending}
    cfg=dict(jobs=pending,lock=digest(lock),models=models)
    timeout='' if limit_seconds is None else f'timeout -k 2 {max(1,int(limit_seconds))} '
    with (out/'native.log').open('ab',buffering=0) as log,subprocess.Popen(SSH+[f'cd {sub} && export PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && {timeout}python -u whole.py --width {width} --port {port} --inputs {INPUTS} --parent {REMOTE}/motor_{fixed[:16]}.pt'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as p:
        p.stdin.write((json.dumps(cfg)+'\n').encode())
        for name,h in models.items():
            path=weightsdir/(name+'.pt');assert digest(path)==h
            p.stdin.write(struct.pack('>Q',path.stat().st_size));p.stdin.write(path.read_bytes())
        p.stdin.flush()
        while line:=p.stdout.readline():
            msg=json.loads(line);key=msg['name'];assert key in permitted
            n=msg['size'];assert 0<n<60_000_000
            data=p.stdout.read(n);assert hashlib.sha256(data).hexdigest()==msg['sha'] and len(data)==n
            file=out/key;file.parent.mkdir(exist_ok=True)
            tmp=file.with_suffix('.partial')
            with tmp.open('wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
            tmp.replace(file)
            with (out/'transport.jsonl').open('a') as logbook:logbook.write(json.dumps(msg)+'\n')
            p.stdin.write((msg['sha']+'\n').encode());p.stdin.flush();permitted.remove(key)
        status=p.wait()
        if status:raise RuntimeError(f"Native rollout process exited with status {status}")
        assert not permitted
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('all','seed11','remaining'),default='all');p.add_argument('--width',type=int,default=3);p.add_argument('--port',type=int,default=27840);args=p.parse_args()
    from resume import native_loop
    if args.stage=='remaining' and (ROOT/'fullstep/registration.json').is_file():
        # Protect the brief source-only GPU fit at the native handoff.
        import time
        from confirm import ready as confirmation_ready
        marker=ROOT/'onpolicy/models/weights_lock.json'
        while not marker.is_file():time.sleep(4)
        confirmation_ready(ROOT/'onpolicy/confirmation')
        maybe_confirmation(args)
        from fullstep_native import run as full_run,analyze
        native_loop(lambda opt:full_run(ROOT/'fullstep',opt.width,opt.port),args,ROOT/'fullstep/native')
        analyze(ROOT/'fullstep')
    native_loop(run,args,ROOT/'native')
