"""Collect equal-command LIBERO-Object lift pairs in the native simulator venv."""
import argparse
from pathlib import Path
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/workspace/sim/cfg")
sys.path.insert(0, "/workspace/sim/LIBERO")
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.transform_utils import quat2axisangle


def run_task(out, task_index, layouts):
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    task = suite.get_task(task_index)
    name = task.name.split("pick_up_the_")[1].split("_and_place")[0]
    initial = suite.get_task_init_states(task_index)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_names=["agentview"],
                             camera_heights=256, camera_widths=256, hard_reset=False)
    try:
        env.reset()
        sim = env.sim
        body = env.env.obj_body_id[name + "_1"]
        friction = sim.model.geom_friction.copy()
        gripper = env.robots[0].gripper
        pads = [n for names in gripper.important_geoms.values() for n in names]
        ids = set(sim.model.geom_name2id(n) for n in pads)
        for geom, parent in enumerate(sim.model.geom_bodyid):
            while parent > 0 and parent != body:
                parent = sim.model.body_parentid[parent]
            if parent == body:
                ids.add(geom)
        for layout in layouts:
            path = out / f"{name}_{layout:02}.npz"
            if path.exists():
                continue
            records = []
            script = []
            for reduced in (False, True):
                sim.model.geom_friction[:] = friction
                env.seed(0)
                env.reset()
                obs = env.set_init_state(initial[layout])
                for _ in range(10):
                    obs = env.step([0.] * 6 + [-1.])[0]
                origin = sim.data.body_xpos[body].copy()
                # Choose a top-down grasp near the upper half of the target.
                point = origin.copy()
                obj = env.env.objects_dict[name + "_1"]
                point[2] += max(0., float(obj.top_offset[2]) - .024)
                frames, states, heights = [], [], []

                def observe(obs):
                    frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                    states.append(np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"]].astype(np.float32))
                    heights.append(sim.data.body_xpos[body, 2])

                observe(obs)
                for t in range(96):
                    if not reduced:
                        if t < 38:
                            target = point + [0, 0, .13]
                        else:
                            target = point
                        cmd = np.clip((target - obs["robot0_eef_pos"]) * 14, -1., 1.)
                        if t >= 76:
                            cmd = np.array([0., 0., .55])
                        script.append(np.r_[cmd, 0., 0., 0., 1. if t >= 60 else -1.])
                    if reduced and t == 76:
                        sim.model.geom_friction[list(ids)] = 1e-5
                    obs = env.step(script[t].tolist())[0]
                    observe(obs)
                records.append((np.stack(frames), np.stack(states), np.asarray(heights)))
            rgb, q, z = (np.stack(items) for items in zip(*records))
            if not all(np.array_equal(x[0, :77], x[1, :77]) for x in (rgb, q, z)):
                raise RuntimeError(f"pre-lift replay mismatch: {name} {layout}")
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, prefix=rgb[0,:77], after=rgb[:,77:], q=q, object_z=z,
                                    actions=script, language=task.language, object_name=name, layout=layout,
                                    lift_start=76)
            tmp.replace(path)
            print(name, layout, "object rise cm", np.round(100*(z[:,-1]-z[:,76]),1),
                  "hand rise cm", np.round(100*(q[:,-1,2]-q[:,76,2]),1), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--layouts", type=int, nargs="+", default=[0,7,14,21,28,35])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for index in args.tasks:
        run_task(args.out, index, args.layouts)
