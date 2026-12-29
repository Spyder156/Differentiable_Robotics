"""Stream physically executed native trials, including every consumed plan and both camera views."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

WIRE = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

import numpy as np
import torch
from model import ActorPolicy
from native import array_hash, read_actor
from capable import CapablePolicy
from native_dual import Sensor, calibration
from sim_client import Sim


def stream_bytes(name, data):
    header = dict(name=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    WIRE.write((json.dumps(header) + "\n").encode())
    WIRE.write(data)
    WIRE.flush()
    if sys.stdin.buffer.readline().decode().strip() != header["sha256"]:
        raise IOError("archive did not acknowledge the complete rollout")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def trace_trial(env, camera, actor, case, tag, weight_hash, obs, lock):
    task = camera.ids[camera.clean(obs["task"])]
    language = camera.language[task].detach().cpu().numpy()
    assert case["init"] < obs["n_init"]
    controller = CapablePolicy(*actor) if isinstance(actor, tuple) else ActorPolicy(actor, "cuda")
    previous = np.zeros(7, dtype=np.float32)
    start = (env.fingerprint(), array_hash(obs["img"]), array_hash(obs["wrist"]), array_hash(obs["state"]))
    fields = "a q prev front wrist img wrist_img utility age state launch proposal rgb wrist_rgb frames"
    tr = {field: [] for field in fields.split()}
    for tick in range(obs["max_steps"]):
        front, wrist = yield obs["img"], obs["wrist"]
        q = obs["state"]
        action, info = controller.step(front, wrist, q, previous, language, tick,
                                       force_second=10 if tag.endswith("_at10") else None)
        if info["start"]:
            tr["launch"].append(tick)
            tr["proposal"].append(info["proposal"].copy())
        age = tick - tr["launch"][-1]
        assert info["age"] == age and np.array_equal(action, tr["proposal"][-1][age])
        assert np.all(np.isfinite(action)) and np.max(np.abs(action)) <= 1 and abs(action[6]) == 1
        for label, value in (("a", action.copy()), ("q", q), ("prev", previous), ("front", front),
                             ("wrist", wrist), ("img", array_hash(obs["img"])),
                             ("wrist_img", array_hash(obs["wrist"])), ("age", age),
                             ("utility", float("nan") if info["utility"] is None else info["utility"]),
                             ("state", np.asarray(info["state"], dtype=np.float16))):
            tr[label].append(value)
        if tick % 8 == 0:
            tr["frames"].append(tick)
            tr["rgb"].append(obs["img"][::4, ::4].copy())
            tr["wrist_rgb"].append(obs["wrist"][::4, ::4].copy())
        previous = action.copy()
        result = yield action
        obs.update(result)
        if result["done"]:
            break
    steps = tick + 1
    tr["frames"].append(steps)
    tr["rgb"].append(obs["img"][::4, ::4].copy())
    tr["wrist_rgb"].append(obs["wrist"][::4, ::4].copy())
    launches = np.asarray(tr["launch"])
    for first in range(0, steps, 20):
        offsets = launches[(launches >= first) & (launches < first+20)] - first
        assert offsets[0] == 0 and len(offsets) <= 2
        if first + 15 < steps:
            assert len(offsets) == 2
        if len(offsets) == 2:
            assert 5 <= offsets[1] <= 15
            if tag in ("mature_fixed_11", "strong_fixed_11") or tag.startswith("fixed_") or tag.endswith("_at10"):
                assert offsets[1] == 10
    env._send({"cmd": "end_metrics"})
    ground = env._recv()
    measurements = {k: np.asarray(v) for k, v in ground["fields"].items()}
    assert all(len(value) == steps+1 for value in measurements.values())
    end = (env.fingerprint(), array_hash(obs["img"]), array_hash(obs["wrist"]), array_hash(obs["state"]))
    return dict(**tr, **case, **measurements, tag=tag, weight_sha256=weight_hash, lock=lock, steps=steps,
                success=bool(obs["success"]), start=start, end=end, task_name=obs["task"], task_index=task,
                terminals=np.asarray(ground["terminals"], int), receivers=np.asarray(ground["receivers"], int),
                objects=np.asarray(ground["objects"], str), fixtures=np.asarray(ground["fixtures"], str),
                goals=json.dumps(ground["goals"]), frequency_hz=20)


def batch(envs, pool, camera, actor, cases, tag, weight_hash, lock):
    def reset(item):
        env, case = item
        return env.fresh_reset(case["suite"], case["task"], case["init"])
    observations = list(pool.map(reset, zip(envs, cases)))
    sessions = {i: trace_trial(envs[i], camera, actor, case, tag, weight_hash, obs, lock)
                for i, (case, obs) in enumerate(zip(cases, observations))}
    frames = {i: next(gen) for i, gen in sessions.items()}
    while frames:
        ids = list(frames)
        front, wrist = camera.encode_pair([frames[i][0] for i in ids], [frames[i][1] for i in ids])
        actions = [sessions[i].send((f, w)) for i, f, w in zip(ids, front, wrist)]
        results = list(pool.map(lambda item: envs[item[0]].step(item[1]), zip(ids, actions)))
        for i, obs in zip(ids, results):
            try:
                frames[i] = sessions[i].send(obs)
            except StopIteration as end:
                row = end.value
                buf = io.BytesIO()
                np.savez_compressed(buf, **row)
                name = f"trials/{tag}/{cases[i]['id']}.npz"
                stream_bytes(name, buf.getvalue())
                del frames[i]
                print(name, row["steps"], flush=True, file=sys.stderr)


def weight_for(tag):
    plain = tag.removesuffix("_at10")
    return plain.removeprefix("strong_")


def select(spec, root, done, primary_only=False):
    """Prioritize complete paired wave 1. Reward fits enter only when frozen."""
    order = []
    def add(tags, cases):
        for tag in tags:
            eligible = [case for case in cases if (tag, case["id"]) not in done]
            weight_tag = weight_for(tag)
            if eligible and (root/"models"/(weight_tag+".ready")).is_file():
                order.append((tag, eligible))
    cases = spec["cases"]
    first = cases[:40]
    second = cases[40:]
    primary = [f"{m}_11" for m in spec["modes"]]
    rewards = [f"{m}_11" for m in spec["reward_modes"]]
    add(primary, first[:8])
    if primary_only:
        add(primary, first)
        return order[0] if order else (None, [])
    add(primary, first)
    mature = ["mature_"+tag for tag in primary]
    capable = ["strong_"+tag for tag in primary] if (root/"models/strong_actor.pt").is_file() else []
    add(mature, first[:8])
    add(mature, first)
    add(rewards, first[:8])
    add(["reward_final100_turn_11","reward_final100_direct_11"], first[:8])
    add(["turn_11_at10", "direct_11_at10"], first[:8])
    add(capable, first[:8])
    add(rewards, first)
    add(["turn_11_at10", "direct_11_at10"], first)
    add(capable, first)
    add(["reward_own_direct_11","reward_own_turn_11"], first[:8])
    add(primary, second)
    for seed in spec["seeds"][1:]:
        tags = [f"{m}_{seed}" for m in spec["modes"]]
        add(tags, first[:8])
        add(tags, first)
        add(tags, second)
    return order[0] if order else (None, [])


def run(root, port, width, until, primary_only):
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    spec = json.loads((root/"protocol.json").read_text())
    done = {tuple(x) for x in json.loads((root/"resume.json").read_text())}
    camera = Sensor(root, "ordered")
    calibration(root, "ordered", camera)
    parity = root/"outputs/ordered/sensor_parity.json"
    stream_bytes("sensor_parity.json", parity.read_bytes())
    weights = {}
    capable_motor = None
    serv = root/"inputs/server.py"
    pool = ThreadPoolExecutor(width)
    def client(i):
        return Sim(port=port+i, server=str(serv), log=str(root/"logs"/f"{port+i}.log"))
    envs = list(pool.map(client, range(width)))
    def model_for(tag):
        nonlocal capable_motor
        if tag not in weights:
            weight_tag = weight_for(tag)
            path = root/"models"/(weight_tag+".pt")
            actual = sha(path)
            receipt = json.loads((root/"models"/(weight_tag+".ready")).read_text())
            assert actual == receipt["sha256"]
            policy = ActorPolicy.load(path, device="cuda")
            if tag.startswith("strong_"):
                strong_weights=root/"models/strong_actor.pt"
                if capable_motor is None:
                    assert sha(strong_weights)=="e701e23483b71a3fb4fd3f22573c975c80079618b35b8d539b2993f09b0e1c80"
                    capable_motor=read_actor(strong_weights)
                actor=(policy.model, capable_motor)
            else:
                actor=policy.model
            lock = dict(tag=tag, training=receipt, protocol=sha(root/"protocol.json"),
                        sensor_parity=sha(parity), encoder=spec['source_camera'], gpu=torch.cuda.get_device_name(),
                        actor_runtime=sha(root/"code/model.py"), execution=sha(Path(__file__)),
                        crossover=sha(root/"schedule_crossover.json"), continuation=sha(root/"continuation.json"),
                        capable_motor="e701e23483b71a3fb4fd3f22573c975c80079618b35b8d539b2993f09b0e1c80" if tag.startswith("strong_") else None)
            blob = (json.dumps(lock, sort_keys=True, indent=2)+"\n").encode()
            stream_bytes(f"locks_next/{tag}.json", blob)
            weights[tag] = actor, actual, hashlib.sha256(blob).hexdigest()
        return weights[tag]

    sessions, frames, running = {}, {}, {}
    try:
        while sessions or time.time() < until:
            free = [i for i in range(width) if i not in sessions]
            new = []
            if time.time() < until:
                busy = set(running.values())
                for lane in free:
                    tag, pending = select(spec, root, done | busy, primary_only)
                    if not tag:
                        break
                    case = pending[0]
                    new.append((lane, tag, case))
                    busy.add((tag, case["id"]))
            def reset(job):
                lane, _, case = job
                return envs[lane].fresh_reset(case["suite"], case["task"], case["init"])
            for (lane, tag, case), obs in zip(new, pool.map(reset, new)):
                actor, actual, lock = model_for(tag)
                session = trace_trial(envs[lane], camera, actor, case, tag, actual, obs, lock)
                sessions[lane], running[lane], frames[lane] = session, (tag, case["id"]), next(session)
            if not sessions:
                if primary_only and all((f"{m}_11", c["id"]) in done for m in spec["modes"] for c in spec["cases"][:40]):
                    break
                time.sleep(2)
                continue
            lanes = sorted(sessions)
            front, wrist = camera.encode_pair([frames[i][0] for i in lanes], [frames[i][1] for i in lanes])
            actions = [sessions[i].send((f,w)) for i,f,w in zip(lanes,front,wrist)]
            observations = pool.map(lambda pair: envs[pair[0]].step(pair[1]), zip(lanes,actions))
            for lane, obs in zip(lanes,observations):
                try:
                    frames[lane] = sessions[lane].send(obs)
                except StopIteration as result:
                    row=result.value
                    tag, identifier = running.pop(lane)
                    packet=io.BytesIO()
                    np.savez_compressed(packet, **row)
                    name=f"trials/{tag}/{identifier}.npz"
                    stream_bytes(name, packet.getvalue())
                    print(name, row["steps"], flush=True, file=sys.stderr)
                    done.add((tag,identifier))
                    del sessions[lane],frames[lane]
    finally:
        list(pool.map(lambda env: env.close(), envs))
        pool.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=27710)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--until", type=float, required=True)
    p.add_argument("--primary-only", action="store_true")
    args = p.parse_args()
    run(args.root, args.port, args.width, args.until, args.primary_only)
