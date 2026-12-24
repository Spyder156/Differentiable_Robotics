"""Collect training-only native rewards for continuing and all four stop times."""
import argparse
from pathlib import Path

import numpy as np

from generate import RANGES, TRIALS, save_npz, write_json
from native import MugTask
from timing import STEPS, advance, history, start


def collect(root, shard, shards):
    prefix_dir = root / 'prefixes'
    label_dir = root / 'train_rewards'
    prefix_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    env = MugTask()
    try:
        for init in RANGES['train']:
            for rep in range(TRIALS):
                if (init * TRIALS + rep) % shards != shard:
                    continue
                trial = f'f{init:03d}_s{rep:02d}'
                label_file = label_dir / (trial + '.json')
                if label_file.exists():
                    continue
                start(env, init, rep)
                hashes = {}
                for step in range(1, max(STEPS) + 1):
                    advance(env)
                    if step in STEPS:
                        rgb, proprio, action, hashes[step] = history(env)
                        path = prefix_dir / f'{trial}_t{step:02d}.npz'
                        save_npz(path, rgb=rgb, proprio=proprio, prev_action=action,
                                 decision_idx=np.int32(len(rgb)-1))
                env.record = False
                rewards = [int(env.finish(False))]
                for step in STEPS:
                    start(env, init, rep)
                    for _ in range(step):
                        advance(env)
                    if history(env)[-1] != hashes[step]:
                        raise RuntimeError(f'Unverified train fork {trial}, step {step}')
                    env.record = False
                    rewards.append(int(env.finish(True)))
                write_json(label_file, dict(trial_id=trial, group=init, rewards=rewards, hashes=hashes))
                print(trial, rewards, flush=True)
    finally:
        env.env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('shard', type=int)
    parser.add_argument('shards', type=int)
    args = parser.parse_args()
    collect(args.root, args.shard, args.shards)
