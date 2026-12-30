"""Release sealed full-width/bridge training jobs on the original pod after every weight arrives on HDD."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

from mirror import BASE,REMOTE,write


def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as src:
        for buf in iter(lambda:src.read(1<<20),b''):h.update(buf)
    return h.hexdigest()


def release(name):
    folder=BASE/name;manifest=folder/'archive_verified.json'
    files=json.loads(manifest.read_text());assert 'fit.complete' in files
    checked={}
    for seed in (11,22,33):
        for steps in (600,2400):
            family=folder/'models'/f'family_{seed}_{steps}.json';models=json.loads(family.read_text())['models']
            assert set(models)=={'fixed','direct','turn'}
            for mode,digest in models.items():
                key=f'models/{mode}_{seed}_{steps}.pt';receipt=folder/'models'/f'{mode}_{seed}_{steps}.json'
                assert sha(folder/key)==digest==files[key]==json.loads(receipt.read_text())['weights'];checked[key]=digest
    assert len(checked)==18
    digest=sha(manifest);r='/tmp/fair_motion_models'
    subprocess.run(REMOTE+[f'printf %s {digest} > {r}/{name}.verified'],check=True)
    script='intact_resume.py' if name=='intact' else 'bridge_fit.py'
    for _ in range(30):
        check=subprocess.run(REMOTE+[f"pgrep -f '^python -u {script}$'"],capture_output=True)
        if check.returncode==1:break
        assert check.returncode==0
        time.sleep(3)
    else:raise RuntimeError(f'{name} release marker signed but fit process still running')
    write(folder/'released.json',(json.dumps(dict(producer_archive=digest,weights=checked,normal_process_exit=True,original_pod_retained=True),indent=2)+'\n').encode())


def main():
    remaining={'intact','bridge'}
    while remaining:
        for name in tuple(remaining):
            if (BASE/name/'archive_verified.json').is_file():release(name);remaining.remove(name)
        if remaining:time.sleep(15)


if __name__=='__main__':main()
