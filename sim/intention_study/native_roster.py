"""Prospective physical enrollment independent of task outcomes and training progress."""
import hashlib,json,sys
from pathlib import Path

SUITES=('spatial','object','goal','10')
H=Path('/media/raghav/HardDrive1/ActionTokenisation/intention_study')


def stable(key):return hashlib.sha256(str(key).encode()).hexdigest()


def cases(layouts):
    by_suite={s:sorted(range(10),key=lambda t:stable(('intention-physical-roster-v1',s,t))) for s in SUITES}
    return [dict(id=f'{s}_t{t:02d}_i{l:02d}',suite=s,task=t,layout=l,source_reward_task=s!='10' and t<6,actor_training_scope='unseen-long' if s=='10' else 'familiar-short') for j in range(10) for l in layouts for s in SUITES for t in [by_suite[s][j]]]


def register():
    all_cases=cases((16,46));source=[x for x in cases((3,13,23,33,28)) if x['source_reward_task']];dev=[x for x in source if x['task']==0 and x['layout']==28]
    spec=dict(version=1,nominal=all_cases,source_reward=source,source_development=dev,swap_ticks=[15,75],swap_arms=['sham','previous','zero'],
        protocol='The ordered command and persistent intention decoders each use the same warm, source-trained 96-dimensional mixer input and a 20-command horizon. Fixed timing launches every ten controls. Geometry commits at each 20-control block start and exactly once in phases 5 through 15. Compare both policy types at each timing and record every actual native query and feedback command. Whole official BDDL success evaluated only at termination. All paths and unreached prescribed swaps remain included.',
        swap='At absolute control 15 or 75 of an independent trajectory on the final seed11 intention-fixed motor, once only, replace the currently active 96-D intention with its own preceding launch intention, its own current intention, or zero while preserving contemporaneous state, camera, age=5, and fixed cadence. The next ordinary query is five controls later. Retain all matched/unmatched prefixes and exact per-tick digests; saved physical prefix replay establishes strict comparisons. Swaps at 15 and 75 are separate paths on the same predefined enrolled starts.',
        acquisition='Every treatment uses the identical case roster, canonical official saved reset and same public observation path. A fresh native simulator scene is constructed before each trajectory. Physical validity checks reconstruct applied actions, command queues, current age, planner calls, first initial state, end finger commands, task instruction and both view hashes. No object poses, segmentation or native terminal signal enters the policy. The original released warm upstream motor saw 30 short instructions and no LIBERO-10 demonstrations in its new fit, while historical camera pretraining exposure is separate.',
        source_selection='Source PG sees six tasks per familiar suite and source layouts3/13/23/33; layout28 is distinct validation. Final in-study layouts16/46 are excluded from these. Layout16 and46 have historical use in different earlier campaigns. The twelve short tasks indexed6..9 are reward-fitter held, but the warm action initializer saw their demonstrations. LIBERO10 is the genuinely unseen action-instruction suite.',
        outcome='One real action per 20Hz native control, identical horizons220 spatial/280 object/300 goal/520 long, ten open-gripper settle steps. Count all official native successes including cases completed before the scheduled swap, and separately estimate strict reached pairs at the decision. Estimate task-clustered paired bootstrap intervals. Films use synchronized original exterior/wrist snapshots, physical query/override ticks and the full interval around each intervention.')
    h=H/'native';h.mkdir(exist_ok=True,parents=True);p=h/'roster.json';blob=(json.dumps(spec,indent=2,sort_keys=True)+'\n').encode()
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(stable('intention-physical-roster-v1'),len(all_cases),hashlib.sha256(blob).hexdigest())

if __name__=='__main__':register()
