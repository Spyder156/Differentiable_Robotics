"""Fingerprint every official initialization used in the four native LIBERO suites."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('LIBERO_CONFIG_PATH','/workspace/sim/cfg')
sys.path.insert(0,'/workspace/sim/LIBERO')
import numpy as np
import torch
from libero.libero import benchmark


def measure():
    rows={}
    benches=benchmark.get_benchmark_dict()
    for suite in ('libero_spatial','libero_object','libero_goal','libero_10'):
        b=benches[suite]()
        for tid in range(b.n_tasks):
            states=np.stack([np.asarray(x) for x in b.get_task_init_states(tid)])
            key=f'{suite}_{tid}'
            rows[key]=dict(shape=list(states.shape),dtype=states.dtype.str,
                           sha256=hashlib.sha256(np.ascontiguousarray(states).tobytes()).hexdigest())
    return dict(torch=torch.__version__,origin=torch.__file__,entries=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--reference',type=Path)
    args=p.parse_args();d=measure()
    if args.reference:
        ref=json.loads(args.reference.read_text())['entries']
        if d['entries']!=ref:
            raise ValueError('Official initializations differ between runtimes')
    args.out.write_text(json.dumps(d,indent=2))
    print('Verified',len(d['entries']),'tasks and',sum(x['shape'][0] for x in d['entries'].values()),'initial states with',d['torch'],flush=True)
