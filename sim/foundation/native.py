"""Roll out a frozen official foundation policy under independently learned causal clocks."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from multiprocessing.connection import Client
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from clock import Clock, FrozenReadout
from native_anchor import AnchorAssets
from protocol import setup, filehash
from sim_client import Sim


def seed_at(spec, ordinal):
    tag = 'pi05-libero-v1/'+'/'.join(str(e) for e in (*spec, ordinal))
    return int.from_bytes(sha256(tag.encode()).digest()[:8], 'little')


def atomic(path, obj):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def reset_signature(sim, obs):
    h = sha256()
    for name in ('img', 'wrist', 'state'):
        h.update(obs[name].tobytes())
    return sim.fingerprint(), h.hexdigest()


@torch.inference_mode()
def execute(spec, arm, sim, obs, signature, connection, base, readouts, out, lock_hash):
    task, horizon = obs['task'], obs['max_steps']
    readout = readouts.get(arm)
    if readout:
        readout.reset()
        anchor = base.state(base.task_id(task))
    clock = Clock(arm, readout.threshold if readout else 0.)
    actions, states, starts, seeds, scores, commands = [], [], [], [], [], []
    rgb, wrist, frame_steps, latencies = [], [], [], []
    previous = np.zeros(7, np.float32)
    def frame(t):
        rgb.append(obs['img'][::2, ::2]); wrist.append(obs['wrist'][::2, ::2]); frame_steps.append(t)
    started = time.monotonic()
    for t in range(horizon):
        if t%8 == 0:
            frame(t)
        score = np.nan
        if readout:
            f = base.vision_batch([obs['img']])[0]
            score = readout.score(anchor.observe(f), obs['state'], previous)
        scores.append(score)
        if clock.tick(t, previous, score):
            seed = seed_at(spec, len(starts)); seeds.append(seed); starts.append(t)
            req = dict(img=obs['img'], wrist=obs['wrist'], state=obs['state'], task=task, seed=seed)
            before = time.monotonic()
            connection.send(req)
            plan = connection.recv()
            latencies.append(time.monotonic()-before)
            commands.append(plan)
        action = plan[t-starts[-1]]
        actions.append(action); states.append(obs['state']); previous = action
        obs = sim.step(action)
        if obs['done']:
            break
    steps = len(actions); frame(steps)
    if arm != 'fixed10':
        for left in range(0, steps-31, 32):
            if sum(left <= i < left+32 for i in starts) != 4:
                raise RuntimeError(f'32-step quota violation: {starts}')
    if len(starts) > 1 and (min(np.diff(starts)) < 5 or max(np.diff(starts)) > 10):
        raise RuntimeError('Duration bounds violated')
    path = out/arm; path.mkdir(parents=True, exist_ok=True)
    name = f'{spec[0]}_t{spec[1]:02}_i{spec[2]:02}'
    trace = path/(name+'.npz')
    tmp = trace.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, rgb=rgb, wrist=wrist, frame_steps=frame_steps, action=actions, state=states,
                            plans=commands, cut_steps=starts, score=np.float32(scores), noise_seeds=np.uint64(seeds),
                            latency_s=latencies, end_state=obs['state'])
    tmp.replace(trace)
    row = dict(suite=spec[0], task=spec[1], init=spec[2], instruction=task, arm=arm, steps=steps,
               calls=len(starts), cut_steps=starts, success=bool(obs['success']), horizon=horizon,
               initial_sim_sha256=signature[0], initial_camera_proprio_sha256=signature[1],
               lock_sha256=lock_hash, seconds=time.monotonic()-started, trace=trace.name)
    atomic(trace.with_suffix('.json'), row)
    print('RESULT', arm, name, int(row['success']), steps, len(starts), round(row['seconds'], 1), flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True); p.add_argument('--socket', required=True)
    p.add_argument('--port', type=int, default=17600); p.add_argument('--stage', choices=['all','validation','test'],default='all')
    a = p.parse_args(); registered=setup(a.root); lock_hash=filehash(a.root/'protocol.json')
    sources = sorted(a.root.glob('code/sim_server.py'))
    if len(sources)!=1: raise RuntimeError('Expected registered native server')
    def fresh_clients(n, stack):
        sims=[]
        for j in range(n):
            sim=Sim(port=a.port+j,server=str(sources[0]),log=str(a.root/f'native_sim_{j}.log'))
            stack.callback(sim.close); sims.append(sim)
        return sims
    phases=[]
    if a.stage!='test': phases.append(('validation', registered['validation'], ['fixed10']))
    if a.stage!='validation':
        phases.extend((f'wave{i+1}', wave, registered['conditions']) for i,wave in enumerate(registered['waves']))
    base=None; readouts={}
    with Client(a.socket, family='AF_UNIX') as conn:
        for phase,specs,arms in phases:
            if len(arms)>1 and base is None:
                base=AnchorAssets()
                readouts={k:FrozenReadout(a.root.parent/'models'/f'{k}_s11.pt') for k in ('geometry','free')}
            out=a.root/'native'/phase
            with ExitStack() as stack:
                sims=fresh_clients(len(arms),stack)
                for spec in specs:
                    name=f'{spec[0]}_t{spec[1]:02}_i{spec[2]:02}'
                    def valid(arm):
                        path=out/arm/(name+'.json')
                        if not path.exists(): return False
                        row=json.loads(path.read_text())
                        if row['lock_sha256']!=lock_hash or not path.with_suffix('.npz').exists():
                            raise ValueError('Unverified prior native row')
                        return True
                    if all(valid(arm) for arm in arms): continue
                    observations=[sim.fresh_reset(*spec) for sim in sims]
                    signatures=[reset_signature(sim,obs) for sim,obs in zip(sims,observations)]
                    if len(set(signatures))!=1: raise RuntimeError(f'Unmatched native reset {spec} {signatures}')
                    for arm,sim,obs,sig in zip(arms,sims,observations,signatures):
                        if valid(arm):
                            row=json.loads((out/arm/(name+'.json')).read_text())
                            if [row['initial_sim_sha256'],row['initial_camera_proprio_sha256']]!=list(sig):
                                raise ValueError('Retry initial state differs')
                            continue
                        execute(spec,arm,sim,obs,sig,conn,base,readouts,out,lock_hash)
            (out/'complete').touch()
        conn.send(None)


if __name__ == '__main__':
    main()
