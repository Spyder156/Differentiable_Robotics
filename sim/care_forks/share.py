"""Mirror the reusable compact labels and causal tensors to the shared experiment namespace."""
import json
from pathlib import Path
import subprocess
from study import ROOT,HERE,REMOTE,SSH,record,digest

def copy(p,remote):
    sha=digest(p);cmd=f'mkdir -p {str(Path(remote).parent)} && if ! test -s {remote} || test "$(sha256sum {remote} | cut -d" " -f1)" != {sha}; then cat > {remote}.copying && test "$(sha256sum {remote}.copying | cut -d" " -f1)" = {sha} && mv {remote}.copying {remote}; else cat >/dev/null; fi'
    with p.open('rb')as f:subprocess.run(SSH+[cmd],stdin=f,check=True)
    return dict(sha256=sha,bytes=p.stat().st_size)

if __name__=='__main__':
    assert (ROOT/'complete.json').is_file()
    index={}
    for s in ('fit','validation','test'):
        for k in ('compact.npz','rewards.npz','cases.json','verified.json'):
            target='release/'+s+'/'+k;index[target]=copy(ROOT/s/'release'/k,REMOTE+'/'+target)
    for p,k in [(ROOT/'registration.json','release/registration.json'),(ROOT/'roster.json','release/roster.json'),(HERE/'README.md','release/dataset.md')]:
        index[k]=copy(p,REMOTE+'/'+k)
    record(ROOT/'shared_compact.json',dict(remote=REMOTE,files=index,raw_camera_source=str(ROOT),model_lock=digest(ROOT/'fits/lock.json'),predictions=digest(ROOT/'fits/decision_lock.json')),True)
    copy(ROOT/'shared_compact.json',REMOTE+'/release/complete.json')
