"""Re-execute a complete C reference on B, comparing commands, observations and endpoints."""
import argparse
import json
from hashlib import sha256
from multiprocessing.connection import Client
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--socket',required=True);p.add_argument('--port',type=int,default=17710)
    a=p.parse_args();root=a.root;out=root/'parity'
    sys.path.insert(0,str(root/'code'))
    from native import execute,reset_signature,atomic
    from sim_client import Sim
    native=root/'code/sim_server.py'
    prior=root/'expected_C/10_t00_i45'
    expected=json.loads(prior.with_suffix('.json').read_text())
    plan=dict(C_trace=sha256(prior.with_suffix('.npz').read_bytes()).hexdigest(),
              B_runner=sha256(Path(__file__).read_bytes()).hexdigest(),
              upstream=(root/'runtime.complete').read_text().strip(),
              input_manifest=sha256((root/'assets/gcs_objects.json').read_bytes()).hexdigest())
    atomic(out/'setup.json',plan)
    lock=sha256((out/'setup.json').read_bytes()).hexdigest()
    sim=Sim(port=a.port,server=str(native),log=str(out/'native.log'))
    try:
        obs=sim.fresh_reset('10',0,45);sig=reset_signature(sim,obs)
        same_start=sig==(expected['initial_sim_sha256'],expected['initial_camera_proprio_sha256'])
        with Client(a.socket,family='AF_UNIX') as conn:
            execute(('10',0,45),'fixed10',sim,obs,sig,conn,None,{},out/'native',lock)
            conn.send(None)
    finally:sim.close()
    fresh=out/'native/fixed10/10_t00_i45'
    actual=json.loads(fresh.with_suffix('.json').read_text())
    fields={}
    with np.load(prior.with_suffix('.npz')) as c,np.load(fresh.with_suffix('.npz')) as b:
        for key in ['action','plans','state','end_state','cut_steps','frame_steps','rgb','wrist','noise_seeds']:
            x,y=c[key],b[key];n=min(len(x),len(y));eq=bool(np.array_equal(x,y))
            fields[key]=dict(exact=eq,C_shape=list(x.shape),B_shape=list(y.shape))
            if key!='noise_seeds':
                shared=np.abs(x[:n].astype(np.float64)-y[:n].astype(np.float64))
                fields[key].update(common_max_abs=float(shared.max()),common_mean_abs=float(shared.mean()))
            if key in ('action','plans','rgb','wrist','state'):
                differing=np.flatnonzero(np.any(x[:n]!=y[:n],axis=tuple(range(1,x.ndim))))
                fields[key]['first_difference']=int(differing[0]) if len(differing) else None
        first_plan_max=float(np.max(np.abs(c['plans'][0]-b['plans'][0])))
    checks=dict(source=plan,identical_native_fingerprint=sig[0]==expected['initial_sim_sha256'],
                identical_initial_camera_and_proprio=sig[1]==expected['initial_camera_proprio_sha256'],
                first_plan_max_abs=first_plan_max,C_steps=expected['steps'],B_steps=actual['steps'],
                C_success=expected['success'],B_success=actual['success'],checks=fields,
                B_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version',
                                               '--format=csv,noheader'],text=True).strip())
    ok=bool(same_start and all(v['exact'] for v in fields.values()) and expected['success']==actual['success'])
    checks['exact']=ok;atomic(out/'comparison.json',checks)
    print(json.dumps(checks),flush=True)
    if not ok:raise RuntimeError('Full native trajectories differ; inspect comparison.json before releasing study')


if __name__=='__main__':main()
