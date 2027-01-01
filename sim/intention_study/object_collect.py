"""Observe the first qualifying mid-plan lift on a sealed set of native starts."""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from native_env import Language, ROOT, rgb56
from pixel_actor import PixelPolicy
from sim_client import Sim


def collect(slot, mug_tapes=False):
    out = ROOT / ("mug_evidence" if mug_tapes else "object_evidence")
    out.mkdir(exist_ok=True)
    os.environ.update(LIBERO_CONFIG_PATH=str(ROOT / "cfg"), GRIP_PAIRS="1",
                      MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    torch.set_num_threads(1)
    actor = PixelPolicy.load(ROOT / "inputs/fixed_11_9600.pt", "cpu")
    words = Language(ROOT / "inputs")
    server = Sim((32096 if mug_tapes else 32092) + slot, venv="/opt/aktok_recovery_sim/venv/bin/python",
                 server=str(ROOT / "code/object_server.py"), log=str(out / f"engine{slot}.log"))
    cases = [(suite, task, layout) for layout in (7, 39) for task in range(10)
             for suite in ("spatial", "object", "goal", "10")]
    if mug_tapes:
        cases = [("10", task, layout) for task in (4, 6, 9) for layout in (6, 21, 35, 48)]
    try:
        for suite, task, layout in cases[slot::2]:
            key = f"{suite}_{task}_{layout}"
            receipt = out / f"{key}.json"
            if receipt.exists():
                continue
            obs = server.fresh_reset(suite, task, layout)
            limit = int(obs["max_steps"])
            goal = words(obs["task"])
            instruction = obs["task"]
            tape = None
            if mug_tapes:
                with np.load(out / "inputs" / f"{key}.npz") as src:
                    assert instruction==str(src["prompt"])
                    tape=src["actions"]
                limit=min(limit,len(tape))
            prev = np.zeros(7, dtype=np.float32)
            actor.reset()
            states, views, robots, commands = (deque(maxlen=32) for _ in range(4))
            found = False
            for t in range(limit):
                if obs.get("done", False):
                    break
                views.append(np.stack([rgb56(obs[k]) for k in ("img", "wrist")]))
                robots.append(obs["state"].copy())
                commands.append(prev.copy())
                action, info = actor.step(obs["img"], obs["wrist"], obs["state"], prev, goal, t)
                states.append(info["state"])
                if t >= 15 and t % 10 in (4, 6, 8):
                    server._send({"cmd": "object_evidence", "contains":"mug" if mug_tapes else ""})
                    images = server._recv()
                    if images is not None:
                        found = True
                        path = out / f"{key}.npz"
                        with path.with_suffix(".part").open("wb") as f:
                            np.savez_compressed(f, **images, tick=t, instruction=instruction, lang=goal,
                                                states=np.stack(states), views=np.stack(views),
                                                robot=np.stack(robots), previous=np.stack(commands),
                                                live=np.stack([obs[k] for k in ("img", "wrist")]))
                        path.with_suffix(".part").replace(path)
                        break
                prev = action.copy() if tape is None else tape[t].copy()
                obs = server.step(prev)
            result = dict(id=key, instruction=instruction, recorded=found, tick=t)
            if found:
                result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            receipt.with_suffix(".part").write_text(json.dumps(result))
            receipt.with_suffix(".part").replace(receipt)
            print(key, found, t, flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    collect(int(sys.argv[1]), "--mug-tapes" in sys.argv[2:])
