"""Replay recorded commands and export both native camera streams after exact verification."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from sim_client import Sim


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as source:
        case = json.loads(str(source["case"]))
        assert not case["dy"]
        desired = source["signatures"]
        actions = source["a"]
        states = source["q"]
        thumbs = {int(t): j for j, t in enumerate(source["frames"])}
        images = [source["front"], source["wrist"]]
        target_done = bool(source["success"])
        steps = int(source["steps"])
        initial = source["initial"].tolist()
    if len(desired) != steps + 1 or len(actions) != steps:
        raise ValueError("Incomplete archived controls")
    simulator = Sim(int(sys.argv[1]), venv="/workspace/sim/venv/bin/python",
                    server=str(root / "sim_server.py"), log=str(root / f"server-{sys.argv[1]}.log"))
    try:
        obs = simulator.fresh_reset(case["suite"], case["task"], case["init"])
        reset_fingerprint = simulator.fingerprint()
        camera = [[], []]
        ticks = [[], []]
        state_ok = []
        state_error = []
        observed_done = []
        for t in range(steps + 1):
            state_ok.append(digest(obs["state"]) == desired[t,2])
            state_error.append(float(np.abs(states[t]-obs["state"]).max()))
            observed_done.append(bool(obs.get("done",False)))
            for j, name in enumerate(("img", "wrist")):
                image = obs[name]
                if digest(image) == desired[t,j]:
                    assert image.shape == (256, 256, 3) and image.dtype == np.uint8
                    if t in thumbs:
                        np.testing.assert_array_equal(image[::4,::4], images[j][thumbs[t]])
                    ticks[j].append(t)
                    camera[j].append(image.copy())
            if t < steps:
                obs = simulator.step(actions[t])
    finally:
        simulator.close()
    blob = io.BytesIO()
    # Only bytes that match the original view's full-image SHA256 can leave this process.
    pack = {k:np.asarray(v).reshape(-1,256,256,3).astype(np.uint8,copy=False)
            for k,v in zip(("front","wrist"),camera)}
    np.savez_compressed(blob, **pack, front_frames=np.asarray(ticks[0], dtype=np.int32),
                        wrist_frames=np.asarray(ticks[1], dtype=np.int32), q_exact=state_ok,
                        q_max_error=state_error, replay_done=observed_done,
                        initial=initial, replay_fingerprint=reset_fingerprint,
                        case=json.dumps(case), steps=steps, success=target_done)
    sys.stdout.buffer.write(blob.getbuffer())


if __name__ == "__main__":
    main()
