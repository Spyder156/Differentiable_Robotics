"""Lock every one-off decision before admitting the first held-out terminal outcome."""
import io
import json
import struct
import subprocess
from dispatch import ROOT,REMOTE,REPO,SSH,command,pack
from protocol import digest,record


def lock():
    directory=ROOT/'models';bank=ROOT/'heldout/observed'
    release=json.loads((bank/'verified.json').read_text())
    assert release['pairs']==release['configured']==240
    spec=json.loads((directory/'weights_lock.json').read_text())
    code={n:(ROOT/'source/producer'/n).read_bytes() for n in ('pixel_model.py','prior_actor.py')}
    code['predict.py']=(REPO/'sim/fair_motion_credit/predict.py').read_bytes()
    source=REMOTE+'/blind';command(f'mkdir -p {source} && tar -xf - -C {source}',input=pack(code))
    path=bank/'sensor.npz';assert digest(path)==release['files']['sensor.npz']
    diagnostic={}
    for n in spec['models']:
        if n.startswith('joint_binary_'):
            r=json.loads((directory/(n+'.json')).read_text())
            diagnostic[n+'.final240']=r['final240_unrated_sha256']
    mix=dict(spec);mix['models']={**spec['models'],**diagnostic}
    with subprocess.Popen(SSH+[f'cd {source} && PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -u predict.py'],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        proc.stdin.write(struct.pack('>Q',path.stat().st_size));proc.stdin.write(path.read_bytes())
        proc.stdin.write((json.dumps(mix)+'\n').encode())
        for n,h in mix['models'].items():
            p=directory/(n+'.pt');assert digest(p)==h
            proc.stdin.write(struct.pack('>Q',p.stat().st_size));proc.stdin.write(p.read_bytes())
        proc.stdin.close();decisions=json.load(proc.stdout);assert proc.wait()==0
    decisions['unselected_full_update']={n:decisions['methods'].pop(n) for n in diagnostic}
    assert len(decisions['ids'])==release['eligible'] and len(decisions['methods'])==24
    record(directory/'decisions.json',decisions,True)
    record(directory/'decision_lock.json',dict(choices=digest(directory/'decisions.json'),observed=digest(bank/'verified.json'),
        weights=digest(directory/'weights_lock.json'),predict=digest(REPO/'sim/fair_motion_credit/predict.py')),True)

if __name__=='__main__':lock()
