"""Retain the small frozen weight service after dropping completed CUDA training processes."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import storage

ROOT=Path('/tmp/fair_motion_models')


def serve(family,expected):
    primary=family=='compact';original='/tmp/fair_motion_outputs_v1.sock'if primary else'/tmp/fair_motion_curvature_v1.sock'
    storage.SOCKET=original;manifest=json.loads(storage.get('list'));assert 'fit.complete'in manifest and expected==hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    temp=original+'.handover';storage.SOCKET=temp;service=storage.Artifacts();storage.SOCKET=original
    for key,d in manifest.items():assert service.put(key,storage.get(key))==d
    os.replace(temp,original);assert json.loads(storage.get('list'))==manifest
    (ROOT/('archive.verified'if primary else'curvature.verified')).write_text(expected+'\n');(ROOT/(family+'_mirrored.ready')).write_text(expected+'\n')
    print('Frozen weights preserved on RAM-only mailbox',family,len(manifest),expected,flush=True)
    while not (ROOT/(family+'_release_mailbox')).exists():time.sleep(20)


def archive_then_handoff():
    import subprocess
    from mirror import BASE,REMOTE
    for name,path in [('compact',BASE/'archive_verified.json'),('curvature',BASE/'curvature/archive_verified.json')]:
        while not path.exists():time.sleep(8)
        msg=json.loads(path.read_text());digest=hashlib.sha256(json.dumps(msg,sort_keys=True).encode()).hexdigest();subprocess.run(REMOTE+[f'cd {ROOT} && if ! test -f {name}_mirrored.ready; then nohup python -u handoff.py {name} {digest} > {name}_handoff.log 2>&1 < /dev/null & fi'],check=True)
        for _ in range(60):
            verify=subprocess.run(REMOTE+[f'cat {ROOT}/{name}_mirrored.ready'],capture_output=True)
            if verify.returncode==0 and verify.stdout.decode().strip()==digest:break
            time.sleep(5)
        else:raise RuntimeError('Archive-to-mailbox verification failed: '+name)
        footprint=BASE/('curvature'if name=='curvature'else'');(footprint/'mailbox_verified.json').write_text(json.dumps(dict(family=name,published=len(msg),manifest_sha=digest,issued=time.time())))

if __name__=='__main__':serve(*sys.argv[1:])if len(sys.argv)>1 else archive_then_handoff()
