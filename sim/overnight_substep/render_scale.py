"""Re-render identical robot states at three pixel sampling densities."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from capture import OffScreenRenderEnv, benchmark, get_libero_path, macros, IMAGE_CONVENTION_MAPPING


def save(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def to_float(rgb):
    bands = [np.asarray(Image.fromarray(band.astype("f")).resize((224, 224), Image.BICUBIC)) for band in rgb.transpose(2, 0, 1)]
    return np.stack(bands, axis=-1).clip(0, 255)


def collect(root):
    out = root / "render_scale"
    out.mkdir(exist_ok=True)
    spec = json.loads((root / "protocol.json").read_text())
    cases = {}
    for case in spec["cases"]:
        cases.setdefault((case["suite"], case["task"]), case)
    design = dict(cases=[c["id"] for c in cases.values()], ticks="First pre-existing registered six-control interval in the first start of each instruction",
                  acquisition="Each 2 ms solver state rendered at 256, 448 and 896 square, fixed agentview and unchanged camera intrinsics. Bicubic downsampling to 224 at all sizes. Keep fractional RGB values. Compare each high-density route with its rounded route and measure the actual native PIL integer resize separately. No manipulation of task actions, state or time.",
                  scores="Full-precision camera angles at 2,4,8,16ms, identical hand-straight center instants for all scales. Paired within task. Absolute pixel displacement and finite-difference geometry measured before and after released DINO and the two equally trained visual encoders. Separately score a fixed per-region Gaussian projection of DINO to 2304 coordinates. Study tests sensitivity to image formation; other variables, including actual occlusion and patch tokenization, remain.",
                  original=hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest(),
                  acquisition_code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scoring_code=hashlib.sha256((root / "render_score.py").read_bytes()).hexdigest())
    lock = out / "protocol.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == design
    else:
        save(lock, design)
    suites = {"10":"libero_10", "goal":"libero_goal", "object":"libero_object", "spatial":"libero_spatial"}
    for case in cases.values():
        name = case["id"]
        dest = out / (name + ".npz")
        if dest.exists():
            continue
        random.seed(0)
        np.random.seed(0)
        suite = benchmark.get_benchmark_dict()[suites[case["suite"]]]()
        task = suite.get_task(case["task"])
        outer = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file), camera_heights=256, camera_widths=256)
        try:
            outer.seed(0)
            outer.reset()
            outer.set_init_state(suite.get_task_init_states(case["task"])[case["init"]])
            for _ in range(10):
                outer.step([0.]*6 + [-1.])
            env = outer.env
            sim = env.sim
            onset = case["onsets"][0]
            with np.load(root/"source"/(name+".npz")) as tape:
                commands = tape["a"][:onset+6]
            with np.load(root/"capture"/(name+".npz")) as reference:
                mask = np.isin(reference["native_tick"], np.arange(onset,onset+6))
                expected = reference["rgb"][mask]
                expected_physics = reference["native_solver"][:len(commands)]
                xyz = reference["xyz"][mask]
                seconds = reference["seconds"][mask]
            pics = {k:[] for k in ("native", "f256", "f448", "f896")}
            original = env._pre_action

            def render_three(a, policy_step=False):
                for size in (256,448,896):
                    raw = sim.render(camera_name="agentview", width=size, height=size, depth=False)
                    rgb = np.ascontiguousarray(raw[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1,::-1])
                    if size == 256:
                        native = np.asarray(Image.fromarray(rgb).resize((224,224),Image.BICUBIC))
                        pics["native"].append(native)
                    pics["f"+str(size)].append(to_float(rgb))
                return original(a, policy_step)

            for tick, action in enumerate(commands):
                env._pre_action = render_three if tick >= onset else original
                outer.step(action)
                assert np.array_equal(np.r_[sim.data.time,sim.data.qpos,sim.data.qvel], expected_physics[tick]), (name,tick)
            native = np.stack(pics["native"])
            assert np.array_equal(native, expected), name
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **{key:np.stack(x) for key,x in pics.items()}, seconds=seconds, xyz=xyz, exact_native=True, exact_solver=True)
            dest.with_suffix(".part").replace(dest)
            print(name, len(seconds), flush=True)
        finally:
            outer.close()
    (out/"capture.complete").write_text("Eight independently replayed instructions.\n")


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
