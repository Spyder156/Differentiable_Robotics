"""Publish a locked source-only selector and compare local/worker inference on an actual source frame."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np
from attention_rollout_protocol import NATIVE
from attention_rollout_publication import put


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage():
    study = NATIVE.parent
    weight = study/'selector/models/selector_weights.npz'
    lock = weight.parent/'weights_lock.json'
    checks = NATIVE/'selector_runtime_verified.json'
    if checks.exists():
        return
    while not lock.exists():
        time.sleep(10)
    record = json.loads(lock.read_text())
    if sha(weight) != record['weights_sha256']:
        raise ValueError('Selector weight checksum mismatch')
    code = Path(__file__).resolve().parent/'attention_selector'
    sys.path.insert(0,str(code))
    from runtime import Selector
    source = next(p for p in sorted((NATIVE/'forks/fit/exposed').glob('*.npz')) if bool(np.load(p)['reached']))
    with np.load(source) as z:
        values = [z[k].copy() for k in ('z_obs','h','robot','held','tick','age')]
    methods = ('direct','turn')
    expected = {key:Selector(weight,key).score(*values) for key in methods}
    checker = """import json, numpy as np
from pathlib import Path
from attention_selector_runtime import Selector
p=Path('selector')
with np.load(p/'source_check.npz') as z:
    x=[z[k] for k in ('z_obs','h','robot','held','tick','age')]
    print(json.dumps({m:Selector(p/'selector_weights.npz',m).score(*x) for m in ('direct','turn')}))
"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tar:
        for path,dest in ((weight,'selector/selector_weights.npz'),(lock,'selector/weights_lock.json'),(code/'runtime.py','code/attention_selector_runtime.py'),(code/'features.py','code/features.py'),(source,'selector/source_check.npz')):
            tar.add(path,arcname=dest)
        item = tarfile.TarInfo('selector/check.py')
        content=checker.encode()
        item.size=len(content)
        tar.addfile(item,io.BytesIO(content))
    host=['bash','probe/attention_rollout_host.sh']
    subprocess.run(host+['cd /workspace/attention_native; mkdir -p selector; tar --no-same-owner -xzf -'],input=buf.getvalue(),check=True)
    out=subprocess.check_output(host+['cd /workspace/attention_native; source code/attention_rollout_env.sh; "$py" selector/check.py'],text=True)
    actual=json.loads(out.strip().splitlines()[-1])
    err=max(abs(actual[m][opt]-expected[m][opt]) for m in methods for opt in expected[m])
    if err>1e-8:
        raise ValueError(f'Local/worker feature-to-score discrepancy {err}')
    put(checks,dict(source_id=source.stem,source_sha256=sha(source),weights=sha(weight),lock=sha(lock),native_runtime=sha(code/'runtime.py'),features=sha(code/'features.py'),maximum_error=err,remote=actual))
    subprocess.run(host+['cd /workspace/attention_native; touch selector/ready'],check=True)


if __name__=='__main__':
    stage()
