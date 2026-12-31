"""Verify the original worker's study-owned spool before removing its archived duplicates."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from extensions import EXT
from queue_protocol import QROOT
from amplitude_protocol import QROOT as AMP
from confirmation import QROOT as CONF
from register import ROOT,seal,sha
from feature_parity import WORKER
from run import SSH

REMOTE=r'''
import hashlib,json,pathlib,socket,sys
req=json.load(sys.stdin);root=pathlib.Path('/dev/shm/aktok_care_pacing');alias=pathlib.Path('/workspace/aktok/care_study/pacing');assert alias.is_symlink() and alias.readlink()==root
assert not any(p.is_symlink()for p in root.rglob('*'))
files={str(p.relative_to(root)):p for p in root.rglob('*')if p.is_file()}
assert set(files)==set(req['files']),sorted(set(files)^set(req['files']))
size=0
for name,f in files.items():
    assert hashlib.sha256(f.read_bytes()).hexdigest()==req['files'][name],name
    size+=f.stat().st_size
for port in range(27950,27954):
    with socket.socket()as s:assert s.connect_ex(('127.0.0.1',port))!=0,port
for p in pathlib.Path('/proc').glob('[0-9]*/cwd'):
    try:working=p.readlink()
    except (FileNotFoundError,PermissionError):continue
    assert not working.is_relative_to(root),str(p)
if req['clean']:
    for f in files.values():f.unlink()
    for d in sorted((p for p in root.rglob('*')if p.is_dir()),key=lambda x:len(x.parts),reverse=True):d.rmdir()
    root.rmdir();alias.unlink()
print(json.dumps(dict(verified_objects=len(files),verified_bytes=size,ports_unbound=list(range(27950,27954)),scoped_tmpfs_exists=root.exists(),scoped_alias_exists=alias.is_symlink(),protected_worker_reachable=True,deleted=req['clean'])))
'''

def close(clean):
    proof=ROOT/'final_verified.json';assert json.loads(proof.read_text())['raw_native_trajectories']==2865
    source={k:ROOT/k for k in ('sentinel','calibration','reference','constant','learned')};source.update({k:EXT/k for k in ('donor','on_source','on_validation','on_test')});source.update({'queue_'+k:QROOT/k for k in ('shadow','train','validation','test')});source.update({'confirm_'+k:CONF/k for k in ('stock','repeat')});source['amplitude']=AMP/'amplitude'
    files={}
    for prefix,base in source.items():
        for f in (base/'producer').iterdir():
            if f.is_file():files[prefix+'/'+f.name]=sha(f)
    files['feature_check/replay.py']=hashlib.sha256(WORKER.encode()).hexdigest()
    import shlex
    out=subprocess.run(SSH+['python -c '+shlex.quote(REMOTE)],input=json.dumps(dict(files=files,clean=clean)),text=True,check=True,capture_output=True)
    receipt=dict(**json.loads(out.stdout),archive=sha(proof),asset_sources_sha=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),study='care_study/pacing',shared_pod_terminated=False)
    seal(ROOT/('worker_released.json'if clean else 'verified_worker_spool.json'),receipt);print(receipt)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--remove-verified-duplicates',action='store_true');close(p.parse_args().remove_verified_duplicates)
