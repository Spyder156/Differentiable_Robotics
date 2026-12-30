"""Stage a small code snapshot and stream native evidence directly from the prepared pod to HDD."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from protocol import ROOT, case, digest, record

REPO=Path(__file__).resolve().parents[2]
REMOTE='/tmp/aktok_fair_motion_credit'
INPUTS='/tmp/aktok_matched_dual_native/inputs'
IDENTITY=Path.home()/'.runpod/ssh/runpodctl-ssh-key'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=12','-o','ServerAliveCountMax=4','-i',str(IDENTITY),'-p','28201','root@213.173.110.156']


def command(script, **kwargs):
    return subprocess.run(SSH+[script],check=True,**kwargs)


def pack(files):
    stream=io.BytesIO()
    with tarfile.open(mode='w',fileobj=stream) as tar:
        for name,data in files.items():
            info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
    return stream.getvalue()


def deploy(a):
    root=a.root;out=root/a.phase;out.mkdir(exist_ok=True,parents=True)
    protocol=root/'protocol.json'
    if a.phase=='smoke':
        rows=[case('object',0,8,stratum,'development',0) for stratum in ('uniform','pulse')]
        record(out/'roster.json',rows,True)
    else:
        original=root/('source_cases.json' if a.phase=='source' else 'heldout_cases.json')
        rows=json.loads(original.read_text())
        if a.wave:rows=[r for r in rows if r['wave']<=a.wave]
        if a.phase=='heldout':
            assert (root/'models/weights_lock.json').exists(),'Fit and select the native-return clocks before test'
            if (root/'fullstep/registration.json').exists():
                import time
                while not (root/'fullstep/models/weights_lock.json').exists():time.sleep(5)
        record(out/'roster.json',rows,True)
    code={'collect.py':(REPO/'sim/fair_motion_credit/collect.py').read_bytes(),
          'pixel_model.py':(REPO/'sim/fair_motion_models/model.py').read_bytes(),
          'prior_actor.py':(REPO/'sim/matched_dual_actor/model.py').read_bytes(),
          'protocol.json':protocol.read_bytes(),'roster.json':(out/'roster.json').read_bytes()}
    # Resume the exact scientific runner and model bytes used for calibration, even if other study
    # branches add unrelated policy helpers to the checkout while these long native jobs execute.
    if a.phase in ('source','heldout'):
        frozen=root/'source/producer'
        for n in ('collect.py','pixel_model.py','prior_actor.py'):
            if (frozen/n).is_file():code[n]=(frozen/n).read_bytes()
    snapshot={k:hashlib.sha256(v).hexdigest() for k,v in code.items()}
    directory=out/'producer';directory.mkdir(exist_ok=True)
    for name,data in code.items():
        path=directory/name
        if path.exists():assert hashlib.sha256(data).hexdigest()==digest(path),(name,'source snapshot changed after launch')
        else:path.write_bytes(data)
    owned=REMOTE+'/'+a.phase
    command(f'mkdir -p {owned}/code && tar -xf - -C {owned}/code',input=pack(code))
    prefix=f'cd {owned}/code && export PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py && '
    if a.phase=='smoke':
        generate="""import torch,pathlib;from pixel_model import PixelActor; p=pathlib.Path('smoke.pt');torch.manual_seed(91);m=PixelActor('fixed');torch.save({'mode':'fixed','state':m.state_dict()},p) if not p.exists() else None"""
        command(prefix+'python -c '+shlex.quote(generate))
        parent=owned+'/code/smoke.pt';sha=command('sha256sum '+parent,stdout=subprocess.PIPE,text=True).stdout.split()[0]
    else:
        assert a.weights.is_file() and a.weights.suffix=='.pt'
        sha=digest(a.weights);receipt=json.loads(a.weights.with_suffix('.json').read_text())
        assert (receipt['mode'],receipt['seed'],receipt['steps'],receipt['sha256'])==('fixed',11,2400,sha)
        training_code=receipt['source']['source_scripts']
        assert snapshot['pixel_model.py']==training_code['model.py'] and snapshot['prior_actor.py']==training_code['prior_actor.py']
        record(out/'parent.json',receipt,True)
        parent=REMOTE+'/motor_'+sha[:16]+'.pt'
        existing=command('test ! -f '+parent+' || sha256sum '+parent,stdout=subprocess.PIPE,text=True).stdout.split()
        if existing:assert existing[0]==sha
        else:
            # One compact checkpoint only; native output/sensor arrays are never written to overlay.
            cmd=f'test "$(df -PB1 {REMOTE} | tail -1 | awk \'{{print $4}}\')" -gt {a.weights.stat().st_size+3000000} && cat > {parent}.part && test "$(sha256sum {parent}.part|cut -d\' \' -f1)" = {sha} && mv {parent}.part {parent}'
            with a.weights.open('rb') as f:command(cmd,stdin=f)
    complete={p.stem for p in (out/'branches').glob('*.npz')}
    command(f'cat > {owned}/resume.json',input=json.dumps(sorted(complete)).encode())
    native=command(f'sha256sum {INPUTS}/server.py {INPUTS}/sim_client.py {INPUTS}/sim_server.py {INPUTS}/text_clip.npz {INPUTS}/tasks.json',stdout=subprocess.PIPE,text=True).stdout
    inputs={p:h for h,p in [line.split(maxsplit=1) for line in native.splitlines()]}
    record(out/'source_lock.json',dict(actor=sha,source=snapshot,native=inputs,protocol=digest(protocol),role=a.phase,roster=digest(out/'roster.json')),True)
    fake=' A deterministic random shape-test motor; excluded from scientific results.' if a.phase=='smoke' else ''
    print(f'{a.phase} starts {len(rows)}, remaining {2*len(rows)-len(complete)} native paths.{fake}',flush=True)
    args=['python','-u','collect.py','--weights',parent,'--sha256',sha,'--protocol','protocol.json','--roster','roster.json',
          '--resume',owned+'/resume.json','--port',str(a.port),'--width',str(a.width)]
    recycle=a.phase=='heldout' and 2*len(rows)-len(complete)>96
    if recycle:args+=['--max-cases','48']
    with (out/'native.log').open('ab',buffering=0) as log,subprocess.Popen(SSH+[prefix+shlex.join(args)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as native:
        try:
            while header:=native.stdout.readline():
                item=json.loads(header);key=Path(item['name'])
                assert len(key.parts)==2 and key.parts[0]=='branches' and key.suffix=='.npz' and not key.is_absolute()
                count=item['size'];assert 0<count<=90000000
                target=out/key;target.parent.mkdir(exist_ok=True);tmp=target.with_suffix('.partial')
                h=hashlib.sha256()
                with tmp.open('wb') as f:
                    while count:
                        chunk=native.stdout.read(min(count,1<<20))
                        if not chunk:raise EOFError(key)
                        count-=len(chunk);h.update(chunk);f.write(chunk)
                    f.flush();os.fsync(f.fileno())
                assert h.hexdigest()==item['sha']
                if target.exists():assert digest(target)==item['sha']
                tmp.replace(target)
                with (out/'transport.jsonl').open('a') as f:
                    f.write(json.dumps(dict(**item,utc=datetime.now(timezone.utc).isoformat()))+'\n')
                native.stdin.write((item['sha']+'\n').encode());native.stdin.flush()
        finally:native.stdin.close()
        if native.wait():raise RuntimeError('Native worker stopped; inspect '+str(out/'native.log'))
    total=len(list((out/'branches').glob('*.npz')))
    assert total==(len(complete)+96 if recycle else 2*len(rows))
    return recycle

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('smoke','source','heldout'),required=True)
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--weights',type=Path);p.add_argument('--wave',type=int)
    p.add_argument('--width',type=int,default=4);p.add_argument('--port',type=int,default=27840);args=p.parse_args()
    if args.phase=='heldout':
        from resume import native_loop
        native_loop(deploy,args,args.root/args.phase)
    else:
        while deploy(args):pass
