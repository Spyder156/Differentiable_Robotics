"""Run two genuine destination launches per twenty controls using a frozen split router."""
import argparse
import json
from pathlib import Path
import runpy
import sys

import multichunk
from rollout import digest


class CheckedController:
    def __init__(self, controller):
        self.inner = controller
        self.time = self.launches = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self, task_id, seed=None):
        self.inner.reset(task_id, seed=seed)
        self.time = self.launches = 0

    def fork(self):
        return CheckedController(self.inner.fork())

    def step(self, z, state, previous, **kwargs):
        action, info = self.inner.step(z, state, previous, **kwargs)
        phase = self.time % 20
        if phase == 0:
            self.launches = 0
            if not info['start']:
                raise ValueError('A dense block must start with a native launch')
        if info['start']:
            self.launches += 1
            if phase and not (5 <= phase <= 15 and self.launches == 2):
                raise ValueError(f'Invalid dense split at phase {phase}')
        if phase == 19 and self.launches != 2:
            raise ValueError('A complete twenty-control block must have two launches')
        self.time += 1
        return action, info


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--dense-runtime', type=Path, required=True)
    p.add_argument('--motor-weights', type=Path, required=True)
    arg, rest = p.parse_known_args()
    if '--schedule' not in rest or rest[rest.index('--schedule')+1] != 'quota40':
        raise ValueError('Dense split evaluation requires the registered common query budget')
    if '--inertia' in rest or '--mask-inertia' in rest:
        raise ValueError('Unexpected image fusion in the isolated split comparison')
    sys.path.insert(0,str(arg.dense_runtime.resolve().parent))
    import dense_runtime
    if Path(dense_runtime.__file__).resolve() != arg.dense_runtime.resolve():
        raise RuntimeError('Resolved dense controller source differs from the requested source')
    if '--lock' in rest:
        record = json.loads(Path(rest[rest.index('--lock') + 1]).read_text())
        sources = {Path(k).resolve():v for k,v in record['source_sha256'].items()}
        for name in (Path(__file__), arg.dense_runtime, arg.motor_weights):
            if sources.get(name.resolve()) != digest(name):
                raise ValueError(f'Dense native input missing from lock: {name}')
    original = multichunk.DestinationController
    def make(checkpoint, **options):
        if Path(checkpoint).resolve() == arg.motor_weights.resolve():
            return original(checkpoint, **options)
        # The frozen dense router owns the split, our outer trace verifier independently
        # enforces its exact 20-frame quota. Underlying motor timing may be overridden.
        options.pop('schedule', None)
        selected = dense_runtime.DenseController(checkpoint, arg.motor_weights, **options)
        return CheckedController(selected)
    multichunk.DestinationController = make
    entry = Path(__file__).with_name('rollout.py')
    sys.argv = [str(entry), *rest]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
