"""Measure warm wall-clock latency at batch one during real simulator control."""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from native_anchor import AnchorAssets
from online import Online, load
from sim_client import Sim


def milliseconds(a,b):
    return 1000 * (b-a)


@torch.inference_mode()
def measure(root, official, socket):
    assets = AnchorAssets()
    bank = load(root)
    records = {}
    signatures = []
    with Client(socket, family='AF_UNIX') as motor:
        for index, mode in enumerate(('fixed8','signed_1')):
            env = Sim(port=20621+index, server=str(official/'code/sim_server.py'),
                      log=str(root/'logs'/f'latency_env{index}.log'))
            try:
                obs = env.fresh_reset('90', 0, 11)
                signatures.append(env.fingerprint())
                state = assets.state(assets.task_id(obs['task'])) if assets._clean(obs['task']) in assets.task_ids else None
                if state is None:
                    # Use exactly the same registered language vectors as the online panel.
                    with np.load(root/'new_language.npz') as f:
                        first = len(assets.words)
                        for j, sentence in enumerate(f['sentences']):
                            assets.task_ids[assets._clean(str(sentence))] = first+j
                        assets.words = torch.cat([assets.words, torch.as_tensor(f['tokens'],device=assets.device,dtype=assets.words.dtype)])
                        assets.wordmask = torch.cat([assets.wordmask, torch.as_tensor(f['mask'],device=assets.device,dtype=assets.wordmask.dtype)])
                    state = assets.state(assets.task_id(obs['task']))
                clock = Online(mode, bank.get(mode,[]))
                prev = np.zeros(7,np.float32)
                rows = []
                calls = 0
                for t in range(80):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    z = torch.zeros(256,device='cuda') if mode=='fixed8' else state.observe(assets.vision_batch([obs['img']])[0])
                    cut,_ = clock.tick(t,z,obs['state'],prev)
                    torch.cuda.synchronize()
                    observed = perf_counter()
                    if cut:
                        motor.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'],seed=970+calls))
                        plan = motor.recv()
                        clock.observe_plan(plan)
                        issued = t
                        calls += 1
                    prev = plan[t-issued].copy()
                    torch.cuda.synchronize()
                    command = perf_counter()
                    response = env.step(prev)
                    end = perf_counter()
                    obs.update(response)
                    if t >= 16:
                        rows.append(dict(t=t,call=cut,observe_ms=milliseconds(start,observed),
                                         command_ms=milliseconds(start,command),env_ms=milliseconds(command,end)))
                    if response['done']:
                        break
                records[mode] = rows
            finally:
                env.close()
        motor.send(None)
    if len(set(signatures))!=1:
        raise ValueError('Profiling resets differ')
    summary = {}
    for name, rows in records.items():
        if len(rows) < 16:
            raise ValueError('Too few post-warmup control ticks')
        calls = [r['command_ms']-r['observe_ms'] for r in rows if r['call']]
        summary[name] = dict(ticks=len(rows),calls=len(calls),mean_control_ms=float(np.mean([r['command_ms'] for r in rows])),
                             median_observe_ms=float(np.median([r['observe_ms'] for r in rows])), median_called_motor_ms=float(np.median(calls)),
                             median_env_ms=float(np.median([r['env_ms'] for r in rows])))
    (root/'latency.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),scope='one shared start, first 16 controls discarded',summary=summary,rows=records),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('official',type=Path)
    parser.add_argument('socket')
    args=parser.parse_args()
    measure(args.root,args.official,args.socket)
