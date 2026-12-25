"""Verify native RGB, reset fingerprints and streaming clocks while replaying stored official actions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from bridge import InnovationStream
from cached_teacher import CachedTeacher
from native_innovation import check_inputs
from native_anchor import AnchorAssets
from official_clock import Scheduler
from sim_client import Sim


@torch.inference_mode()
def run(package,server,port,require_reference):
    spec,model,bank=check_inputs(package);assets=AnchorAssets();encoder=CachedTeacher(assets)
    engine=Sim(port=port,server=str(server),log=str(package/'smoke_server.log'))
    try:
        with np.load(package/'reference/t00_i14_fixed8.npz') as f:
            ref={k:f[k].copy() for k in ('sim_digest','camera_digest','q','action')}
        obs=engine.fresh_reset('10',0,14);finger=engine.fingerprint();cam=sha256(obs['img'].tobytes()+obs['wrist'].tobytes()+obs['state'].tobytes()).hexdigest()
        same=[finger==str(ref['sim_digest']),cam==str(ref['camera_digest'])]
        if require_reference and not all(same):raise RuntimeError(f'Initial reference differs during native adapter preflight: state={same[0]} camera={same[1]}')
        bridge=InnovationStream(encoder,assets.task_id(obs['task']),'pixels_s11',model);prev=np.zeros(7,np.float32)
        sched={m:Scheduler(m,b) for m,b in bank.items()};choices={m:[] for m in bank};errors=[]
        for tick in range(32):
            errors.append(float(np.abs(obs['state']-ref['q'][tick]).max()))
            y=bridge.observe(obs['img'])
            if not torch.isfinite(y).all() or y.shape!=(256,):raise RuntimeError('Invalid current state')
            for mode,clock in sched.items():
                if clock.tick(tick,y,obs['state'],prev)[0]:choices[mode].append(tick)
            prev=ref['action'][tick];obs.update(engine.step(prev))
        for starts in choices.values():
            if len(starts)!=4 or starts[0]!=0 or starts[2]!=16:raise RuntimeError('Incorrect native quota')
        out=dict(real_native_observations=32,common_initial_state=bool(same[0]),common_first_camera=bool(same[1]),max_observed_proprio_deviation=max(errors),
                 cuts=choices,scope='Playback of recorded fixed8 actual motor commands for adapter parity only. No new foundation proposals or placement endpoints in this test.')
        (package/'smoke.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
    finally:engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=Path);p.add_argument('server',type=Path);p.add_argument('--port',type=int,default=17983);p.add_argument('--require-reference',action='store_true')
    a=p.parse_args();run(a.package,a.server,a.port,a.require_reference)

