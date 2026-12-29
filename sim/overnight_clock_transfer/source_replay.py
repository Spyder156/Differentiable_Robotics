"""Replay an existing stock ACT episode through the new clock deployment before testing."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from native import Camera, observe_trial, read_actor
from transfer_design import BASE, atomic, sha
from transfer_native import ClockControl


@torch.inference_mode()
def replay(root):
    torch.set_float32_matmul_precision("highest")
    sys.path.insert(0, str(BASE / "inputs"))
    from sim_client import Sim
    reference = sorted((BASE / "strong_native/stock_11_stock").glob("spatial_t00_i*.npz"))[0]
    weight = BASE / "strong_source/bidi_11.pt"
    actor = read_actor(weight)
    cam = Camera(BASE / "inputs", Path(os.environ["INERTIA_V1C"]))
    server = Sim(port=23001, server=str(BASE / "inputs/server.py"), log=str(root / "logs/source_server.log"))
    try:
        with np.load(reference) as expected:
            case = {k: expected[k].item() for k in ("suite", "task", "init")}
            observation = server.fresh_reset(case["suite"], case["task"], case["init"])
            trial = observe_trial(server, cam, actor, root, "fixed", case, observation, sha(root / "protocol.json"),
                                  lambda a, g: ClockControl(a, g, case, 11, "fixed", None, None), sha(weight))
            frame = next(trial)
            while True:
                action = trial.send(cam.encode([frame])[0])
                try:
                    frame = trial.send(server.step(action))
                except StopIteration as complete:
                    result = complete.value
                    break
            matched = {k: bool(np.array_equal(result[k], expected[k]))
                       for k in ("start", "q", "z", "a", "launch", "img", "end", "success")}
            receipt = dict(source=reference.name, controls=len(result["a"]), exact=matched)
            atomic(root / "source_replay.json", receipt)
            print(receipt, flush=True)
            assert all(matched.values()), receipt
    finally:
        server.close()


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
