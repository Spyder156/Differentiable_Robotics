"""Evaluate the unchanged pretrained motor at registered calls on the exact miniature scenes."""
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import os
import sys
import time

import numpy as np
from sim_client import Sim

ROOT = Path("/workspace/fair_reference")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def seed(case, draw, tick):
    # Common noise at common physical times, also between nominal and perturbed branches.
    key = f"fair-motion/{case['suite']}/{case['task']}/{case['init']}/{draw}/{tick}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def execute(env, policy, case, interval, draw, path):
    obs = env.fresh_reset(case["suite"], case["task"], case["init"])
    instruction, horizon = obs["task"], obs["max_steps"]
    initial = [env.fingerprint(), *(digest(obs[k]) for k in ("img", "wrist", "state"))]
    if case["dy"]:
        env._send({"cmd": "set_shift", "dy": case["dy"]})
        assert env._recv()
    actions, starts, plans, latencies = [], [], [], []
    frames, front, wrist, states, signatures = [], [], [], [], []
    for tick in range(horizon+1):
        states.append(obs["state"])
        signatures.append([digest(obs[k]) for k in ("img","wrist","state")])
        if tick % 5 == 0 or obs.get("done") or tick == horizon:
            frames.append(tick)
            front.append(obs["img"][::3,::3].copy())
            wrist.append(obs["wrist"][::3,::3].copy())
        if obs.get("done") or tick == horizon:
            break
        if tick % interval == 0:
            start = time.monotonic()
            policy.send(dict(img=obs["img"], wrist=obs["wrist"], state=obs["state"],
                             task=instruction, seed=seed(case,draw,tick)))
            plan = policy.recv()
            latencies.append(time.monotonic()-start)
            assert plan.shape == (10, 7) and np.isfinite(plan).all()
            starts.append(tick)
            plans.append(plan)
        action = plan[tick-starts[-1]]
        actions.append(action)
        obs = env.step(action)
    if case["dy"]:
        env._send({"cmd":"shift_receipt"})
        movement = env._recv()
        if len(actions)>=23:
            assert np.isclose(movement["immediately_after"][1]-movement["before"][1],case["dy"])
    else:
        movement = None
    with path.with_suffix(".part").open("wb") as out:
        np.savez_compressed(out, action=actions, starts=starts, plans=plans, latency=latencies, frames=frames,
                            front=front,wrist=wrist,q=states,signatures=signatures,initial=initial,
                            instruction=instruction,success=bool(obs.get("success",False)),steps=len(actions),
                            interval=interval,draw=draw,case=json.dumps(case),movement=json.dumps(movement))
    path.with_suffix(".part").replace(path)


def main():
    protocol=json.loads((ROOT/"protocol.json").read_text())
    checkpoint=Path("/opt/aktok_openpi_recovery/assets_verified").read_text()
    assert len([line for line in checkpoint.splitlines() if line.endswith(": OK")])==16
    out=ROOT/"trials"
    out.mkdir(exist_ok=True)
    native=ROOT/"sim_server.py"
    os.environ["BASE_SIM_SERVER"]=str(native)
    con=Client(str(ROOT/"policy.sock"),family="AF_UNIX")
    try:
        for draw in (11,22):
            for interval in (10,8):
                for split in ("final","stress"):
                    server=native if split=="final" else ROOT/"stress_server.py"
                    env=Sim(28601,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(server),log=str(ROOT/"env.log"))
                    try:
                        for case in protocol[split]["cases"]:
                            file=out/f"{case['id']}_fixed{interval}_draw{draw}.npz"
                            if file.exists():
                                continue
                            execute(env,con,case,interval,draw,file)
                            print("saved",file.name,flush=True)
                    finally:
                        env.close()
    finally:
        con.send(None)
        con.close()
    (ROOT/"complete").write_text("finished\n")


if __name__ == "__main__":
    main()

