"""Native previously applied gripper-command clock with a frozen destination controller."""
import json
from pathlib import Path
import runpy
import sys

import analytic_clock
import multichunk
from rollout import digest


class GripperDestination(multichunk.DestinationController):
    def reset(self,task_id,seed=None):
        super().reset(task_id,seed=seed)
        self.gripper_clock=analytic_clock.GripperClock()

    def step(self,zt,proprio,previous_action,**kwargs):
        if 'force_start' in kwargs:
            raise ValueError('The analytic clock owns every launch decision')
        prior=float(previous_action[6])
        clock=self.gripper_clock
        request=bool(clock.pending[0] or (clock.t>=2 and (prior>0)!=bool(clock.previous[0])))
        cut=bool(clock.tick([prior])[0])
        action,info=super().step(zt,proprio,previous_action,force_start=cut,**kwargs)
        if bool(info['start'])!=cut:
            raise RuntimeError('Native planner launch diverged from the registered gripper clock')
        # The saved event score marks the outstanding observed command transition.
        # Age and the exact quota can independently schedule a refresh.
        info.update(score=float(request),logit=float('nan'),threshold=float('nan'))
        return action,info


def main():
    args=sys.argv[1:]
    if '--schedule' not in args or args[args.index('--schedule')+1]!='quota40':
        raise ValueError('The analytic control requires the registered 40-tick budget')
    if '--lock' in args:
        reg=json.loads(Path(args[args.index('--lock')+1]).read_text())
        for file in (Path(__file__),Path(analytic_clock.__file__)):
            if not any(Path(k).resolve()==file.resolve() and value==digest(file) for k,value in reg['source_sha256'].items()):
                raise ValueError('The analytic native runtime must be included in the prospective lock')
    multichunk.DestinationController=GripperDestination
    entry=Path(__file__).with_name('rollout.py')
    sys.argv=[str(entry),*args]
    runpy.run_path(str(entry),run_name='__main__')


if __name__=='__main__':
    main()
