"""Execute terminal-credit candidates and their fixed clocks on fresh native validation and test states."""
import json
import hashlib
from pathlib import Path
import torch
from joint import System
from native_engine import Assets,Native
from reward_source import collect,assign,VALID,TEST
from reward_fit import METHODS,fit
from train_actor import ROOT,atomic,digest


def run(root):
    torch.set_float32_matmul_precision('highest')
    first=Native(root,18820)
    try:
        for seed in (11,22):collect(root,seed,first)
    finally:first.close()
    for seed in (11,22):fit(root,seed)
    runner=Native(root,18820)
    try:
        for seed in (11,22):
            for method in ('prior',*METHODS):
                path=(root/'joint'/f'joint_{seed}.pt' if method=='prior' else root/'reward/models'/f'{method}_{seed}.pt')
                receipt=json.loads(path.with_suffix('.json').read_text());weight=digest(path)
                if receipt['weights']!=weight:raise ValueError('Terminal-credit checkpoint changed')
                ck=torch.load(path,weights_only=True);net=System('joint').cuda().eval();net.load_state_dict(ck['weights'])
                b=Assets(root,'straight',seed);assign(root,b,net,weight,Path(__file__).with_name('REWARD.md'))
                spec=dict(weights=weight,method=method,seed=seed,base=b.spec_hash,script=digest(Path(__file__)))
                lock=root/'locks'/f'reward_{method}_{seed}.json'
                if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Changed reward deployment')
                atomic(lock,spec);b.spec_hash=digest(lock)
                dest=root/'reward/validation'/f'{method}_{seed}_learned'
                runner.run(b,'signed',net.clock,ck['threshold'],weight,VALID,dest)
                for label in ('learned','fixed'):
                    learned=label=='learned'
                    runner.run(b,'signed' if learned else 'fixed',net.clock if learned else None,ck['threshold'],weight if learned else '',
                               TEST,root/'native/reward'/f'{method}_{seed}_{label}')
    finally:runner.close()


if __name__=='__main__':run(ROOT)
