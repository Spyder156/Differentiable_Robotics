"""Encode the new observations on the original GPU, without opening their branch outcomes."""
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from register import ROOT,OUT
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'dec29_path_recovery'))
from features import send,recv,project,sha

def extract():
    cases=json.loads((OUT/'protocol.json').read_text())['cases']
    target=OUT/'features';target.mkdir(exist_ok=True)
    command=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=20','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','28201','root@213.173.110.156',
       'cd /dev/shm/dec29_path_recovery && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u features.py worker']
    with (OUT/'encoder.log').open('a') as log:
        worker=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            info=json.loads(recv(worker.stdout))
            assert info['pca']==sha(ROOT/'dec28_straight/runtime/projections.npz')
            def encode(frames):
                packet=io.BytesIO();np.savez_compressed(packet,rgb=frames)
                send(worker.stdin,packet.getvalue())
                return np.load(io.BytesIO(recv(worker.stdout)))
            base=ROOT/'grasp_branch/stopping';file='f000_s00_t01.npz'
            with np.load(base/'prefixes'/file) as ref:
                original=encode(ref['rgb'])
            with np.load(base/'features'/file) as ref,np.load(ROOT/'dec28_straight/runtime/projections.npz') as weights:
                assert np.array_equal(original,project(ref['inertia'],weights))
            for case in cases:
                dest=target/(case['key']+'.npz')
                if dest.is_file():continue
                src=OUT/'observations'/dest.name
                while not src.is_file():time.sleep(4)
                with np.load(src) as obs:
                    x=np.column_stack((encode(obs['rgb']),obs['q'],obs['prev'])).astype(np.float16)
                    assert x.shape==(39,559)
                    with dest.with_suffix('.part').open('wb') as f:np.savez_compressed(f,x=x,native_hashes=obs['native_hashes'])
                    dest.with_suffix('.part').replace(dest)
            features=[]
            for c in cases:
                with np.load(target/(c['key']+'.npz')) as z:features.append(z['x'])
            np.savez_compressed(OUT/'confirm.npz',x=np.stack(features),ids=[c['key'] for c in cases],groups=[c['group'] for c in cases])
            (OUT/'camera.json').write_text(json.dumps({**info,'source_bitwise_exact':True,'confirm_sha256':sha(OUT/'confirm.npz')},indent=2))
        finally:
            worker.stdin.close();worker.wait(timeout=45)

if __name__=='__main__':extract()
