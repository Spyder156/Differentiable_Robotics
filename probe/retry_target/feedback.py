"""Prospective visual reacquisition after fingers release and retract."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serve(weights):
    from retry_localize import RetryTarget
    model = RetryTarget(weights, device='cpu')
    nbytes = 8 * 128 * 128 * 3
    while True:
        data = sys.stdin.buffer.read(nbytes)
        if not data:
            return
        frames = np.frombuffer(data, np.uint8).reshape(8, 128, 128, 3)
        xy, confidence = model.estimate(frames)
        reply = xy[np.argsort(confidence)[-5:]].mean(0)
        sys.stdout.buffer.write(np.asarray(reply, dtype='<f8').tobytes())
        sys.stdout.buffer.flush()


def trial(args, spec):
    from generate import MugTask, prefix, branch, save_npz, write_json
    proc = subprocess.Popen([args.torch_python, __file__, 'serve', str(args.weights)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    env = MugTask()
    estimates = []

    def observe(frames):
        assert frames.shape == (8, 128, 128, 3) and frames.dtype == np.uint8
        proc.stdin.write(frames.tobytes())
        proc.stdin.flush()
        xy = np.frombuffer(proc.stdout.read(16), '<f8')
        if len(xy) != 2 or not np.isfinite(xy).all():
            raise ValueError('Invalid camera reply')
        estimates.append(xy.tolist())
        return xy

    try:
        for j, row in enumerate(spec['rows']):
            if j % args.shards != args.shard:
                continue
            uid = row['id']
            result = args.out / 'rows' / (uid + '_replan.json')
            if result.exists():
                continue
            _, _, _, digest = prefix(env, row['init'], row['seed'])
            expected = json.loads((args.dataset / 'private' / (uid+'.json')).read_text())['digest']
            if digest != expected:
                raise ValueError('Replay fork mismatch: ' + uid)
            estimates.clear()
            success, frames, steps = branch(env, True, before_reacquire=observe)
            assert len(estimates) == 1
            rel = 'frames/' + uid + '.npz'
            save_npz(args.out / rel, rgb=frames)
            write_json(result, dict(id=uid, replan=True, retry_xy=estimates[0], success=success,
                                    steps=steps, frames_path=rel, verified_fork=digest))
    finally:
        env.env.close()
        proc.stdin.close()
        proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['lock','run','serve'])
    p.add_argument('weights', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--dataset', default=Path('dataset'), type=Path)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--torch-python', default='/usr/local/bin/python')
    args = p.parse_args()
    if args.mode == 'serve':
        return serve(args.weights)
    lock = args.out / 'lock.json'
    if args.mode == 'lock':
        (args.out / 'rows').mkdir(exist_ok=True,parents=True)
        (args.out / 'frames').mkdir(exist_ok=True)
        rows = [json.loads(x) for x in (args.dataset / 'test.jsonl').read_text().splitlines()]
        assert len({r['id'] for r in rows}) == 96
        with lock.open('x') as f:
            json.dump(dict(method='mean of five most confident visual predictions in last eight retreat frames',
                           model=sha(args.weights), script=sha(Path(__file__)),
                           rows=[{k:r[k] for k in ['id','init','seed']} for r in rows]), f)
    else:
        spec = json.loads(lock.read_text())
        assert sha(args.weights) == spec['model'] and sha(Path(__file__)) == spec['script']
        trial(args, spec)


if __name__ == '__main__':
    main()
