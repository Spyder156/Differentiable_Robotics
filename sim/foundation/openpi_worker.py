"""Local, isolated official OpenPI JAX inference process, including LIBERO transforms."""
import argparse
from multiprocessing.connection import Listener
import os
from pathlib import Path

import numpy as np
from openpi_client import image_tools
from openpi.policies import policy_config
from openpi.training import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--socket', required=True)
    args = parser.parse_args()
    cfg = config.get_config('pi05_libero')
    if (cfg.model.action_horizon, cfg.model.action_dim) != (10, 32):
        raise RuntimeError('Unexpected OpenPI configuration')
    policy = policy_config.create_trained_policy(cfg, args.root/'assets/pi05_libero')
    def transform(rgb):
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(rgb, 224, 224))
    with Listener(args.socket, family='AF_UNIX') as listener:
        os.chmod(args.socket, 0o600)
        print('OpenPI checkpoint loaded', flush=True)
        with listener.accept() as connection:
            while True:
                try:
                    row = connection.recv()
                except EOFError:
                    break
                if row is None:
                    break
                inputs = {'observation/image':transform(row['img']), 'observation/wrist_image':transform(row['wrist']),
                          'observation/state':row['state'], 'prompt':row['task']}
                noise = np.random.default_rng(row['seed']).standard_normal((10, 32), dtype=np.float32)
                pred = np.asarray(policy.infer(inputs, noise=noise)['actions'], dtype=np.float32)
                if pred.shape != (10, 7) or not np.isfinite(pred).all():
                    raise ValueError(f'Invalid official action array {pred.shape}')
                connection.send(pred)


if __name__ == '__main__':
    main()
