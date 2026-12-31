"""Native LIBERO timing trials with a shared released policy, noise and query schedule."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common import Motor, array_sha, past_rows, write_array
from observer import Observer
from sim_client import Sim

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())


def uniform(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


def packets(plan):
    normal = plan[4:8]
    slow = np.repeat(normal[:2], 2, axis=0).copy()
    slow[:, :6] *= 0.5
    return normal, slow


def cost(proposal, reference):
    delta = np.abs(proposal[:, :6] - reference[:, :6])
    jaw = np.sign(proposal[:, 6]) != np.sign(reference[:, 6])
    return delta[:, :3].mean() + delta[:, 3:].mean() + jaw.mean()


@torch.inference_mode()
def representation(motor, observer, history, task, plan):
    observations, commands = zip(*past_rows(history))
    visual, text = motor.features([motor.frame(o, task) for o in observations])
    q = np.asarray([o["state"] for o in observations])
    args = [torch.from_numpy(np.asarray(x))[None] for x in (visual, text, q, commands, plan)]
    score, _, _, turn = observer(*args, torch.tensor([4]))
    return np.concatenate((turn[0].numpy(), [score.item()], q[-1], q[-1]-q[-2], plan[4:8].ravel())).astype("f")


def run_case(env, motor, observer, spec, arm, split, model, threshold, rate):
    suite, tid, layout = spec
    key = f"{suite}/{tid}/{layout}/{PROTOCOL['draw']}"
    name = f"{suite}_t{tid}_i{layout}.npz"
    out = ROOT / "outputs" / split / arm / name
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    source = split == "source" and arm == "fixed"
    fork_tick = -1
    if arm == "fork":
        with np.load(out.parent.parent / "fixed" / name) as base:
            if len(base["ticks"]):
                ix = int(uniform(key+"/fork") * len(base["ticks"]))
                if uniform(key+"/stratum") < .5:
                    ix = int(np.argmax(base["advantage"]))
                fork_tick = int(base["ticks"][ix])
    tape = []
    if arm == "task_schedule":
        selected = json.loads((ROOT/"selection.json").read_text())["selected"]["arm"]
        donor = f"{suite}_t{tid}_i{PROTOCOL['splits']['calibration'][0]}.npz"
        with np.load(ROOT/"outputs"/"calibration"/selected/donor) as data:
            tape = data["changed"].tolist()
    obs = env.fresh_reset(suite, tid, layout)
    initial = [env.fingerprint(), *(array_sha(obs[k]) for k in ("img", "wrist", "state"))]
    task, horizon = obs["task"], obs["max_steps"]
    history = deque(maxlen=9)
    prev = np.zeros(7, np.float32)
    ticks, xrows, advantage, changed, actions, snapshots, hashes, front, wrist = ([] for _ in range(9))
    queries = 0
    prefix = []
    for tick in range(horizon):
        if obs.get("done"):
            break
        history.append((obs, prev.copy()))
        age = tick % 8
        if age == 0:
            plan = motor.plan(obs, task, key, tick)
            queries += 1
            tail = plan[4:8]
            hashes.append(array_sha(obs["state"]))
            if tick % 16 == 0:
                front.append(obs["img"][::2,::2].copy())
                wrist.append(obs["wrist"][::2,::2].copy())
        if age == 4:
            normal, slow = packets(plan)
            ticks.append(tick)
            take = False
            if source or model is not None:
                x = representation(motor, observer, history, task, plan)
                xrows.append(x)
                if source:
                    snapshots.append([array_sha(plan), *(array_sha(obs[k]) for k in ("img","wrist","state"))])
                    fresh = motor.plan(obs, task, key, tick)[:4]
                    advantage.append(cost(normal, fresh) - cost(slow, fresh))
                else:
                    score = ((x-model["mean"])/model["scale"]) @ model["weight"] + model["bias"]
                    take = bool(score > threshold)
            if arm == "fork" and tick == fork_tick:
                take = True
                prefix = [array_sha(np.asarray(actions)), array_sha(plan), *(array_sha(obs[k]) for k in ("img","wrist","state"))]
            if tape:
                take = bool(tape[(tick//8) % len(tape)])
            if arm == "random":
                take = uniform(f"{key}/{tick}/random") < rate
            changed.append(take)
            tail = slow if take else normal
        prev = plan[age] if age < 4 else tail[age-4]
        actions.append(prev.copy())
        obs = env.step(prev)
    if arm == "fork":
        with np.load(out.parent.parent / "fixed" / name) as base:
            assert np.array_equal(base["initial"], initial)
            if fork_tick >= 0:
                assert array_sha(base["actions"][:fork_tick]) == prefix[0]
                assert np.array_equal(base["hashes"][:fork_tick//8+1], hashes[:fork_tick//8+1])
                ix = int(np.flatnonzero(base["ticks"] == fork_tick)[0])
                expected = base["snapshots"][ix].tolist()
                assert expected == prefix[1:], (name, fork_tick, dict(zip(("plan","exterior","wrist","state"), [a==b for a,b in zip(expected,prefix[1:])])) )
    write_array(out, initial=initial, success=bool(obs.get("success")), actions=actions, steps=len(actions), calls=queries,
                shadow_calls=len(advantage), ticks=ticks, x=xrows, advantage=advantage, changed=changed,
                hashes=hashes, fork_tick=fork_tick, prefix=prefix, snapshots=snapshots, front=front, wrist=wrist, instruction=task)
    print(split, arm, name, int(bool(obs.get("success"))), len(actions), sum(changed), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=PROTOCOL["splits"])
    parser.add_argument("arm")
    parser.add_argument("--port", type=int, default=28715)
    parser.add_argument("--model")
    parser.add_argument("--threshold", type=float, default=0)
    parser.add_argument("--rate", type=float, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(ROOT / "turn.pt", map_location="cpu", weights_only=False)
    observer = Observer(ck["vision_dim"], ck["text_dim"], "turn")
    observer.load_state_dict(ck["state"])
    observer.eval()
    model = None
    if args.model:
        with np.load(ROOT / args.model) as data:
            model = dict(data)
    motor = Motor()
    env = Sim(args.port, venv="/opt/aktok_recovery_sim/venv/bin/python", server=str(ROOT / "sim_server.py"), log=str(ROOT / "env.log"))
    try:
        for layout in PROTOCOL["splits"][args.split]:
            for task in PROTOCOL["tasks"]:
                for suite in PROTOCOL["suites"]:
                    run_case(env, motor, observer, (suite,task,layout), args.arm,args.split,model,args.threshold,args.rate)
    finally:
        env.close()


if __name__ == "__main__":
    main()
