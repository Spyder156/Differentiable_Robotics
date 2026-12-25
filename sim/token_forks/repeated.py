"""Execute frozen native-outcome-trained routers repeatedly at a common planning budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from compare import Head
from native_anchor import AnchorAssets
from sim_client import Sim


MODES = ('geometry', 'free', 'fixed10', 'early', 'late', 'alternating')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    for start in (42, 43, 44):
        for tid in range(10):
            if tid >= 6:
                for suite in ('spatial', 'object', 'goal'):
                    yield suite, tid, start, 'gate_heldout'
            yield '10', tid, start, 'anchor_heldout'


class Routers:
    def __init__(self, folder):
        self.models = {}
        lock = json.loads((folder / 'lock.json').read_text())
        for mode in ('geometry', 'free'):
            path = folder / (mode + '.pt')
            if sha(path) != lock['methods'][mode]['sha256']:
                raise ValueError('Router checkpoint has changed')
            ck = torch.load(path, weights_only=True, map_location='cuda')
            nets = []
            for weights in ck['weights']:
                net = Head(ck['mu'].numel(), mode).cuda().eval()
                net.load_state_dict(weights)
                nets.append(net)
            self.models[mode] = ck['mu'], ck['sd'], ck['threshold'], nets

    def duration(self, mode, t, history):
        if t == 0 or mode == 'fixed10':
            return 10
        if mode == 'early':
            return 5
        if mode == 'late':
            return 15
        if mode == 'alternating':
            return 5 if (t // 20) % 2 else 15
        mean, sd, threshold, nets = self.models[mode]
        x = ((torch.stack(history)[None] - mean) / sd).clamp(-6, 6)
        return 5 if torch.stack([net(x) for net in nets]).mean().item() > threshold else 15


def save(path, record):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **record)
    tmp.replace(path)


@torch.inference_mode()
def evaluate(root, trained, ports, server):
    assets = AnchorAssets()
    routers = Routers(trained)
    out = root / 'results'
    out.mkdir(parents=True, exist_ok=True)
    (root / 'logs').mkdir(exist_ok=True)
    source = Path(__file__).parent
    spec = dict(methods=MODES, cases=list(cases()), router_lock=sha(trained / 'lock.json'),
                assets={name:sha(source/name) for name in ('compare.py','repeated.py','native_anchor.py','sim_client.py','sim_server.py')},
                task_inputs='Causal latent scene, measured robot and gripper state, prior motor action',
                schedule='Fixed ten until control 20, then 5+15 or 15+5 within each 20-control block')
    lock = root / 'lock.json'
    encoded = json.dumps(spec, sort_keys=True)
    if lock.exists() and lock.read_text() != encoded:
        raise ValueError('Repeated-deployment lock differs')
    lock.write_text(encoded)
    if len(ports)!=len(MODES):raise ValueError('Each router requires a dedicated simulator')
    sims = []
    try:
        for port in ports:
            sims.append(Sim(port=port, server=str(server), log=str(root / 'logs' / f'{port}.log')))
        with ThreadPoolExecutor(max_workers=len(sims)) as pool:
            for suite, tid, start, group in cases():
                prefix = f'{suite}_{tid:02d}_{start:02d}'
                need = [mode for mode in MODES if not (out / (prefix+'_'+mode+'.npz')).exists()]
                if need and len(need)!=len(sims):need=list(MODES)
                for lower in range(0, len(need), len(sims)):
                    modes = need[lower:lower+len(sims)]
                    obs = list(pool.map(lambda sim:sim.fresh_reset(suite, tid, start), sims[:len(modes)]))
                    digests=list(pool.map(lambda sim:sim.fingerprint(),sims))
                    if len(set(digests))!=1:raise ValueError(f'Native start mismatch BEFORE {prefix}: {digests}')
                    actors = [assets.state(assets.task_id(r['task'])) for r in obs]
                    traces = [dict(history=[], shots=[r['img'][::2,::2].copy()], q=[], action=[], cuts=[],
                                   durations=[], previous=np.zeros(7, np.float32), first=10,
                                   digest=hashlib.sha256(r['img'].tobytes()+r['state'].tobytes()).hexdigest()) for r in obs]
                    alive = list(range(len(modes)))
                    for t in range(obs[0]['max_steps']):
                        commands = []
                        for j in alive:
                            r, trace = obs[j], traces[j]
                            z = actors[j].observe(assets.vision_batch([r['img']])[0])
                            auxiliary = torch.as_tensor(np.r_[r['state'],trace['previous']], device=z.device)
                            trace['history'].append(torch.cat([z.flatten(),auxiliary]).float())
                            trace['history'] = trace['history'][-16:]
                            if t % 20 == 0:
                                trace['first'] = routers.duration(modes[j], t, trace['history'])
                            length = trace['first'] if t % 20 == 0 else 20-trace['first']
                            pred, status = actors[j].command(schedule_length=length)
                            if status['start']:
                                trace['cuts'].append(t)
                                trace['durations'].append(length)
                            applied = assets.native_action(pred)
                            trace['action'].append(applied)
                            trace['q'].append(r['state'])
                            trace['previous'] = applied
                            commands.append(applied)
                            if t and t % 16 == 0:
                                trace['shots'].append(r['img'][::2,::2].copy())
                        responses = list(pool.map(lambda x:sims[x[0]].step(x[1]),zip(alive,commands)))
                        pending = []
                        for j,response in zip(alive,responses):
                            obs[j].update(response)
                            if not response['done'] and t+1<obs[j]['max_steps']:
                                pending.append(j)
                                continue
                            h = traces[j]
                            save(out/(prefix+'_'+modes[j]+'.npz'),dict(
                                suite=suite,task=tid,init=start,group=group,mode=modes[j],instruction=obs[j]['task'],
                                success=bool(response['success']),steps=t+1,cuts=h['cuts'],durations=h['durations'],
                                actions=np.stack(h['action']),q=np.stack(h['q']),start_digest=h['digest'],sim_digest=digests[j],
                                rgb=np.stack(h['shots']+[response['img'][::2,::2].copy()])))
                        alive = pending
                        if not alive:
                            break
                print(prefix, flush=True)
    finally:
        for sim in sims:
            sim.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('trained',type=Path)
    parser.add_argument('--server',type=Path,required=True)
    parser.add_argument('--port',type=int,default=17400)
    parser.add_argument('--engines',type=int,default=6)
    args=parser.parse_args()
    evaluate(args.root,args.trained,range(args.port,args.port+args.engines),args.server)
