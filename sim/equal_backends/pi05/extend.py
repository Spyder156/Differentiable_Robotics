"""Submit previously registered larger rungs using measured elapsed time only."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def ready(root, mode, rung):
    receipt = root / 'outputs' / mode / 'resume' / 'ready.json'
    if not receipt.is_file():
        return False
    return read(receipt)['step'] >= rung


def cost(root, before, after):
    timing = {}
    for mode in ('stock', 'turn'):
        row = read(root / 'outputs' / mode / f'step{before:06d}' / 'receipt.json')
        using = row['compile_warmup_optimizer_eval_seconds']
        # Synchronized optimizer plus the actual paired-window transfers above their last checkpoint.
        # Previous checkpoint compression+verification and native interleaving are costed separately.
        rate = (using['train'] + using['data']) / before
        timing[mode] = {'training_plus_input_seconds_per_step': rate,
                        'projected_seconds': (after - before) * rate * 1.2 + 600}
    return timing


def main(root, last, soft_stop):
    locks = root / 'activity'
    with (locks / 'larger_fit_controller.lock').open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for before, after in ((128, 512), (512, 2048)):
            if after > last:
                break
            while not all(ready(root, mode, before) for mode in ('stock', 'turn')):
                if time.time() >= soft_stop or (root / 'stop_new_work').exists():
                    return
                time.sleep(15)
            receipt = root / 'outputs' / f'capacity_{after}.json'
            if not receipt.exists():
                timing = cost(root, before, after)
                # Interleaved native checkpoints can consume two six-minute shared GPU leases.
                require = sum(item['projected_seconds'] for item in timing.values()) + 720
                now = time.time()
                write(receipt, dict(previous=before, after=after, measured=timing, checked_at=now,
                                    soft_stop=soft_stop, remaining_seconds=soft_stop-now,
                                    projection_with_interleaving_seconds=require, admitted=(now+require <= soft_stop),
                                    inputs='No native goals or source losses read by the capacity decision.'))
            if not read(receipt)['admitted']:
                return
            for mode in ('stock', 'turn'):
                if ready(root, mode, after):
                    continue
                out = root / 'logs' / 'actor' / f'{mode}_{after}.log'
                with out.open('a') as stream:
                    subprocess.run(['bash', 'code/actor/tranche.sh', mode, str(after)], cwd=root,
                                   stdout=stream, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/workspace/full_pi_pilot'))
    parser.add_argument('--last', type=int, choices=(512, 2048), default=2048)
    parser.add_argument('--soft-stop', type=float, required=True)
    main(**vars(parser.parse_args()))
