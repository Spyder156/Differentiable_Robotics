"""On the simulator pod, replay logged applied commands and verify frames before export."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/workspace/aktok/dec29_path_actor/code')
from sim_client import Sim


def capture(sim, file, dest):
    with np.load(file) as data:
        obs = sim.fresh_reset(str(data['suite']), int(data['task']), int(data['init']))
        start_matches = sim.fingerprint() == str(data['start'])
        samples = dict(zip(data['frames'], data['rgb']))
        frames, wrists = [], []
        matched_sensors = matched_frames = 0
        for tick in range(len(data['applied']) + 1):
            rgb = obs['img']
            if tick in samples:
                matched_frames += int(np.array_equal(rgb[::2, ::2], samples[tick]))
            frames.append(rgb)
            wrists.append(obs['wrist'])
            if tick < len(data['applied']):
                matched_sensors += int(np.array_equal(obs['state'], data['q'][tick]))
                obs = sim.step(data['applied'][tick])
        report = dict(start=bool(start_matches), sensors=[matched_sensors,len(frames)-1],
                      frames=[matched_frames,len(samples)], outcome=bool(obs['success']) == bool(data['success']),
                      archive_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        exact = start_matches and report['outcome'] and matched_frames == len(samples) and matched_sensors == len(frames)-1
        print(file.stem, report, flush=True)
        if exact:
            np.savez_compressed(dest / file.name, rgb=np.stack(frames), wrist=np.stack(wrists))
        (dest / file.with_suffix('.json').name).write_text(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--port', type=int, default=24215)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True)
    sim = Sim(port=args.port, server='/workspace/aktok/dec29_path_actor/code/sim_server.py', log=str(args.dest/'sim.log'))
    try:
        for file in sorted(args.source.glob('*.npz')):
            capture(sim, file, args.dest)
    finally:
        sim.close()
