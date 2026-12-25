"""Reproduce LIBERO fixture drift after repeated seeded hard resets on two scenes."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('LIBERO_CONFIG_PATH','/workspace/sim/cfg')
sys.path.insert(0,'/workspace/sim/LIBERO')
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

CASES = [('libero_10',3,42), ('libero_spatial',4,30)]


def snapshot(env, state):
    env.seed(0)
    env.reset()
    env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.]*6+[-1.])
    model = env.sim.model
    fields = ('body_pos','body_quat','geom_pos','geom_quat','geom_rgba','cam_pos','cam_quat',
              'light_pos','site_rgba','mat_rgba','mat_texid','tex_rgb')
    arrays = {key:getattr(model,key).copy() for key in fields if hasattr(model,key)}
    arrays.update(qpos=env.sim.data.qpos.copy(), qvel=env.sim.data.qvel.copy())
    return obs['agentview_image'][::-1,::-1].copy(), arrays


def audit(suite, task_id, init, out):
    bank=benchmark.get_benchmark_dict()[suite]()
    task=bank.get_task(task_id)
    options=dict(bddl_file_name=os.path.join(get_libero_path('bddl_files'),task.problem_folder,task.bddl_file),
                 camera_heights=256,camera_widths=256)
    state=bank.get_task_init_states(task_id)[init]
    e=OffScreenRenderEnv(**options)
    try:
        initial_samplers=list(e.env.object_property_initializers)
        reference, first=snapshot(e,state)
        n_first=len(e.env.object_property_initializers)
        next_image, second=snapshot(e,state)
        n_second=len(e.env.object_property_initializers)
        e.env.object_property_initializers=list(initial_samplers)
        fixed, third=snapshot(e,state)
        n_third=len(e.env.object_property_initializers)
        delta=second['body_pos']-first['body_pos']
        body_shift={e.sim.model.body_id2name(j):delta[j].tolist() for j in np.flatnonzero(np.any(delta!=0,axis=1))}
    finally:
        e.close()
    e=OffScreenRenderEnv(**options)
    try:
        fresh,fourth=snapshot(e,state)
    finally:
        e.close()
    stem=f'{suite}_t{task_id}_i{init}'
    np.savez_compressed(out/(stem+'.npz'),first=reference,repeat=next_image,sampler_restored=fixed,fresh=fresh)
    row=dict(suite=suite,task=task_id,init=init,property_sampler_counts=[len(initial_samplers),n_first,n_second,n_third],
             repeat_mae=float(np.abs(reference.astype(float)-next_image).mean()),body_position_deltas_m=body_shift,
             fresh_equal=bool(np.array_equal(reference,fresh) and all(np.array_equal(first[k],fourth[k]) for k in first)),
             sampler_restored_equal=bool(np.array_equal(reference,fixed) and all(np.array_equal(first[k],third[k]) for k in first)))
    if not row['fresh_equal'] or not row['sampler_restored_equal']:
        raise ValueError('Expected original sampled state after independent reconstruction or sampler restoration')
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[audit(*case,a.output) for case in CASES]
    (a.output/'summary.json').write_text(json.dumps(rows,indent=2))
