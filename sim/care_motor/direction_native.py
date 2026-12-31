"""Fresh paired comparison of the calibrated candidates, ordinary stock, and both sensory objectives."""
import json
from concurrent.futures import ThreadPoolExecutor
from flax import nnx
from pathlib import Path
import jax
import numpy as np
from native import CarePolicy, Sim, run_batch, Encoded, normalize, increment
from fit import OUT,init
from bank import ROOT
from direction_fit import DirectionResidual
from train import unpack

def main():
    src=OUT/'direction';lock=json.loads((src/'source_lock.json').read_text())
    states=[dict(c,init=i,id=f"{c['suite']}_t{c['task']:02d}_i{i}_nominal") for c in json.loads((ROOT/'native_protocol.json').read_text())['final']['cases'] if c['init']==18 and c['task'] in (0,4) for i in (9,37)]
    enc=Encoded(json.loads((ROOT/'normalization.json').read_text()));norm=json.loads((OUT/'delta.json').read_text())
    envs=[];n=3
    try:
        envs=[Sim(30550+i,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(ROOT/'sim_server.py'),log=str(src/f'engine{i}.log')) for i in range(n)]
        with ThreadPoolExecutor(n) as pool:
            for seed in (11,22,33):
                out=src/'native'/str(seed);out.mkdir(parents=True,exist_ok=True)
                for arm in ('stock','sensory','direction'):
                    if arm=='direction':
                        policy=CarePolicy(seed,'sensory',model_type=DirectionResidual,destination=src)
                        assert policy.receipt['sha256']==lock[str(seed)]['weights'][1]
                    else:policy=CarePolicy(seed,arm)
                    todo=[c for c in states if not (out/f"{c['id']}_{arm}_at8.npz").exists()]
                    for i in range(0,len(todo),n):run_batch(policy,enc,envs,pool,todo[i:i+n],out,'at8',measured=lambda x,y:normalize(increment(x,y)[0],norm),variant=arm)
    finally:
        for e in envs:e.close()
    (src/'native.complete').touch()
if __name__=='__main__':main()
