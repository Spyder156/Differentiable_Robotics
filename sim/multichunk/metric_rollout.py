"""Route from one raw camera feature while preserving the common destination motor."""
import argparse
import json
from pathlib import Path
import runpy
import sys

import dense_rollout
import multichunk
import native_anchor
from rollout import digest


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--metric-runtime',type=Path,required=True)
    p.add_argument('--motor-weights',type=Path,required=True)
    p.add_argument('--projection-weights',type=Path,required=True)
    arg,rest=p.parse_known_args()
    if '--schedule' not in rest or rest[rest.index('--schedule')+1]!='quota40':
        raise ValueError('Matched two-launch-per-twenty evaluation requires the registered budget')
    if '--inertia' in rest or '--mask-inertia' in rest or '--vision-batch' in rest:
        raise ValueError('Metric protocol requires singleton DINO and the external projection')
    sys.path.insert(0,str(arg.metric_runtime.resolve().parent))
    import metric_router
    if Path(metric_router.__file__).resolve()!=arg.metric_runtime.resolve():
        raise ValueError('The imported metric router differs from the requested file')
    if '--lock' in rest:
        record=json.loads(Path(rest[rest.index('--lock')+1]).read_text())
        sources={Path(k).resolve():v for k,v in record['source_sha256'].items()}
        for path in (Path(__file__),Path(dense_rollout.__file__),arg.metric_runtime,arg.motor_weights,arg.projection_weights):
            if sources.get(path.resolve())!=digest(path):
                raise ValueError(f'Missing native metric registration for {path}')

    pairs={}
    original_observe=native_anchor.AnchorState.observe
    def observe(self,raw):
        if tuple(raw.shape)!=(13056,):
            raise ValueError('Expected unsmoothed CLS and sixteen pooled patch vectors')
        z=original_observe(self,raw)
        if id(z) in pairs:
            raise RuntimeError('Previous observation feature was not consumed')
        pairs[id(z)]=(z,raw)
        return z
    native_anchor.AnchorState.observe=observe

    class NativeMetric:
        def __init__(self,inner):
            self.inner=inner

        @property
        def local(self):
            return self.inner.local

        def reset(self,task_id,seed=None):
            self.inner.reset(task_id,seed=seed)

        def fork(self):
            return NativeMetric(self.inner.fork())

        def step(self,z,q,previous):
            observed,raw=pairs.pop(id(z))
            if observed is not z:
                raise RuntimeError('Mismatched raw picture and motor state')
            return self.inner.step(z,q,previous,raw_dino=raw)

    original=multichunk.DestinationController
    def build(checkpoint,**options):
        if Path(checkpoint).resolve()==arg.motor_weights.resolve():
            return original(checkpoint,**options)
        options.pop('schedule',None)
        controller=metric_router.MetricController(checkpoint,arg.motor_weights,arg.projection_weights,**options)
        return NativeMetric(dense_rollout.CheckedController(controller))
    multichunk.DestinationController=build
    entry=Path(__file__).with_name('rollout.py')
    sys.argv=[str(entry),*rest]
    runpy.run_path(str(entry),run_name='__main__')
    if pairs:raise RuntimeError('Unconsumed camera features at end of rollout')


if __name__=='__main__':
    main()
