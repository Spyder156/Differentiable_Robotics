"""Locate an equivalent native reset before replaying a scene with layout-order variance."""
import argparse
import os
from pathlib import Path
from capture import Sim, capture, np

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('pattern')
    args = parser.parse_args()
    inputs = sorted((args.root/'input').glob(args.pattern))
    dest = args.root/'matched'
    dest.mkdir(exist_ok=True)
    with np.load(inputs[0]) as d:
        scene = (str(d['suite']), int(d['task']), int(d['init']))
        expected = str(d['start'])
    for seed in range(20):
        os.environ['PYTHONHASHSEED'] = str(seed)
        sim = Sim(port=24216,server='/workspace/aktok/dec29_path_actor/code/sim_server.py',log=str(dest/'sim.log'))
        try:
            sim.fresh_reset(*scene)
            if sim.fingerprint() == expected:
                print('Matching physical reset', seed, flush=True)
                for path in inputs:
                    capture(sim, path, dest)
                break
        finally:
            sim.close()
