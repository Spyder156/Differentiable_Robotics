"""Run matched LIBERO branches that separate visual registration, pose feedback and retry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from recovery_native import HORIZON, Recovery, estimate, weight
from collect import Physical, digest, get_env, pack, shift


class ForwardTracker(Recovery):
    """Track the original remaining phase without opening or rewinding the gripper."""
    def __init__(self, reference, begin, visual):
        super().__init__(reference)
        self.begin = begin
        self.visual = visual
        self.delta = np.zeros(3)

    def action(self, age, image, q):
        if age == 8 and self.visual:
            live = np.asarray(Image.fromarray(image).resize((256, 256), Image.Resampling.BICUBIC))
            self.delta = estimate(self.src, live, (True, False))["delta"]
        i = self.begin + age
        ref = self.r
        if i >= len(ref["action"]):
            return np.r_[np.zeros(6), ref["action"][-1, 6]].astype(np.float32)
        command = ref["action"][i].copy()
        w = weight(i, ref)
        target = ref["q"][i, :3] + w * self.delta
        command[:3] = np.clip(command[:3] + 14 * (target - q[:3]) + (weight(i + 1, ref) - w) * self.delta / .05, -1, 1)
        error = Rotation.from_rotvec(ref["q"][i, 3:6]) * Rotation.from_rotvec(q[3:6]).inv()
        command[3:6] = np.clip(command[3:6] + 2 * error.as_rotvec(), -1, 1)
        return command


def atomic_npz(path, **data):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


def simulate(row, task, timing, ref, arm, output, recovery_factory=None):
    decision = timing["close"] - 6
    env, _, text = get_env(task["suite"], task["task"], row["init"])
    try:
        physics = Physical(env, task["object"])
        obs = physics.settle(shift(row))
        rgb, wrist, pose = pack(obs)
        initial = digest(env.get_sim_state(), physics.d.qacc_warmstart, physics.d.ctrl, rgb, wrist, pose)
        prefix = hashlib.sha256()
        if recovery_factory is not None:
            motor = recovery_factory(ref)
        elif arm.startswith("forward"):
            motor = ForwardTracker(ref, decision, arm == "forward_image_pose")
        else:
            motor = Recovery(ref)
            if arm == "rewind_pose":
                motor.delta = np.zeros(3)
        images, wrists, poses, actions, ticks, grasps, heights = [], [], [], [], [], [], []
        done = False
        previous = np.zeros(7, np.float32)
        for t in range(HORIZON[task["suite"]] + 1):
            rgb, wrist, pose = pack(obs)
            if t <= decision:
                for item in (rgb, wrist, pose, previous):
                    prefix.update(np.ascontiguousarray(item).tobytes())
            coords, _, grasp, _ = physics.read(t)
            grasps.append(grasp[physics.index])
            heights.append(coords[physics.index, 2] - physics.z0[physics.index])
            poses.append(pose)
            if t % 8 == 0 or done or t == HORIZON[task["suite"]]:
                ticks.append(t)
                images.append(rgb[::2, ::2].copy())
                wrists.append(wrist[::2, ::2].copy())
            if done or t == HORIZON[task["suite"]]:
                break
            if t < decision or arm == "carry":
                u = ref["action"][t].copy() if t < len(ref["action"]) else np.r_[np.zeros(6), ref["action"][-1, 6]].astype(np.float32)
            else:
                u = motor.action(t - decision, rgb, pose)
            physics.force(row, t, timing)
            obs, _, done, _ = env.step(u.astype(float).tolist())
            actions.append(u.copy())
            previous = u
        atomic_npz(output, id=row["id"], arm=arm, cohort=row["cohort"], task=row["task_name"],
                   instruction=text, initial=initial, prefix=prefix.hexdigest(), success=bool(done),
                   decision=decision, ticks=ticks, q=poses, actions=actions, rgb=images, wrist=wrists,
                   grasp=grasps, height=np.asarray(heights, dtype=np.float32),
                   offset=motor.delta if motor.delta is not None else np.zeros(3))
    finally:
        env.close()


def main(root, shard, count):
    doc = json.loads((root / "protocol.json").read_text())
    tasks = json.loads((root / "inputs/recovery/protocol.json").read_text())["tasks"]
    sources = {r["key"]: r for r in json.loads((root / "inputs/protocol.json").read_text())["sources"]}
    # Interleave both cohorts across tasks using outcome-independent IDs.
    rows = sorted(doc["rows"], key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    results = root / "results"
    results.mkdir(exist_ok=True)
    for row in rows[shard::count]:
        task = tasks[row["task_name"]]
        timing = sources[row["case"]]["targets"][row["target_idx"]]
        with np.load(root / "inputs/recovery/refs" / (row["task_name"] + ".npz")) as f:
            ref = dict(f)
        for arm in doc["arms"]:
            dest = results / (row["id"] + "_" + arm + ".npz")
            if not dest.exists():
                simulate(row, task, timing, ref, arm, dest)
        print("Completed all five futures", row["id"], flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("shard", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    main(args.root, args.shard, args.count)
