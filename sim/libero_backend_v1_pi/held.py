"""Run one frozen full-size policy cohort and preserve native actions and endpoints."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from native_env import ROOT, digest, file_sha, qualify, terminal, write


ARMS = ("native", "native_return", "geometry_return")
BUDGETS = (128, 512, 2048)
REGISTRATION = "7c07382b0879575784a6cc9fe3ae8dd66e1c09aff38a0f82c0106dcb49acadbb"


CONFIRMATION = "e1d9b1c8b034eec36b05e4f21568e01028790320e1b2d018eb9e261d4c00078b"


def registered_cases(confirmation=False):
    directory = ROOT / ("confirmation" if confirmation else "registry")
    receipt = directory / "registration.json"
    assert file_sha(receipt) == (CONFIRMATION if confirmation else REGISTRATION)
    held = directory / "held.json"
    assert file_sha(held) == json.loads(receipt.read_text())["files"]["held.json"]
    rows = json.loads(held.read_text())["cases"]
    assert len(rows) == len({r["id"] for r in rows}) == 80
    return rows


def cameras(obs):
    pair = (Image.fromarray(obs[key]).resize((64, 64), Image.Resampling.BILINEAR) for key in ("img","wrist"))
    return np.stack(list(map(np.asarray, pair)))


def rollout(env, policy, case, destination, checkpoint_sha, capture=None):
    start_time = time.monotonic()
    native_images, native_ticks = [], []
    obs = env.fresh_reset(case["suite"], case["task"], case["layout"])
    from paired_env import signature
    initial = signature(env, obs)
    reset_metrics=obs["scene"]
    assert case["horizon"] == obs["max_steps"] and case["layout"] < obs["n_init"]
    policy.reset(obs["task"], case["noise"])
    instruction = obs["task"]
    previous = np.zeros(7, np.float32)
    history = {name: [] for name in ("q","a","requested","age","launch_tick","plans","score","time_s",
                                     "front_hash","wrist_hash","photo_tick","photos","open_probability","uniform_draw")}
    for tick in range(case["horizon"]):
        if obs.get("done",False):
            break
        if capture is not None and tick % 5 == 0:
            native_images.append(np.stack((obs["img"],obs["wrist"])))
            native_ticks.append(tick)
        history["q"].append(obs["state"].copy())
        for name in ("front","wrist"):
            image = obs["img" if name == "front" else name]
            history[name+"_hash"].append(bytes.fromhex(digest(image)))
        if tick % 60 == 0:
            history["photos"].append(cameras(obs))
            history["photo_tick"].append(tick)
        before = time.perf_counter()
        action, info = policy.step(obs["img"], obs["wrist"], obs["state"], previous, tick)
        action = np.asarray(action, dtype=np.float32)
        history["time_s"].append(time.perf_counter() - before)
        assert action.shape == (7,) and np.isfinite(action).all()
        if info["launch"]:
            plan = np.array(info["plan"], dtype=np.float32, copy=True)
            assert plan.shape == (10, 7)
            history["plans"].append(plan)
            history["launch_tick"].append(tick)
        age = tick - history["launch_tick"][-1]
        assert age == info["age"] and np.array_equal(action, history["plans"][-1][age])
        history["age"].append(age)
        prob=info.get("open_probability"); draw=info.get("uniform_draw")
        history["open_probability"].append(float(prob) if prob is not None else np.nan)
        history["uniform_draw"].append(float(draw) if draw is not None else np.nan)
        if info.get("clock_sampled",False):
            assert 0<=prob<=1 and float(draw)==np.random.default_rng(np.random.SeedSequence([case["noise"],tick,1])).random()
            assert bool(draw<prob)==bool(info["launch"])
        history["score"].append(np.nan if info["score"] is None else float(info["score"]))
        history["requested"].append(action.copy())
        previous = np.clip(action, -1.0, 1.0)
        history["a"].append(previous.copy())
        obs = env.step(previous)
    outcome = terminal(env, obs)
    length = len(history["a"])
    openings = set(history["launch_tick"])
    for t in range(0, length - 9, 10):
        assert t in openings and sum(k in openings for k in range(t, t+10)) == 2
    history["q"].append(obs["state"].copy())
    history["photos"].append(cameras(obs))
    history["photo_tick"].append(length)
    for key in ("front_hash","wrist_hash"):
        history[key] = np.frombuffer(b"".join(history[key]), dtype=np.uint8).reshape(-1,32)
    trial = destination / (case["id"] + ".npz")
    temporary = trial.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **history, case=json.dumps(case), instruction=instruction,
                            initial=initial, final=signature(env,obs), goal=outcome["goal"],
                            flags=outcome["flags"], clauses=json.dumps(outcome["clauses"]),
                            checkpoint_sha256=checkpoint_sha)
    temporary.replace(trial)
    gallery_sha = None
    if capture is not None:
        capture.parent.mkdir(parents=True,exist_ok=True)
        native_images.append(np.stack((obs["img"],obs["wrist"])))
        native_ticks.append(length)
        tmp=capture.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, rgb=native_images,ticks=native_ticks,launch_tick=history["launch_tick"],
                                actions=history["a"],q=history["q"],case=json.dumps(case),goal=outcome["goal"],
                                instruction=instruction,checkpoint_sha256=checkpoint_sha,raw_sha256=file_sha(trial))
        tmp.replace(capture)
        gallery_sha=file_sha(capture)
    # The simulator fingerprint covers MuJoCo state, controller targets, warm start,
    # gripper state and exterior camera. Stereo and robot hashes are also independent.
    return dict(case_id=case["id"], success=int(outcome["goal"]), control_steps=length,
                plans=len(openings), initial_sha256=initial[0], initial_front=initial[1],
                initial_wrist=initial[2], initial_robot=initial[3], checkpoint_sha256=checkpoint_sha,
                reset_metrics=reset_metrics, raw_sha256=file_sha(trial), gallery_sha256=gallery_sha, elapsed_s=time.monotonic()-start_time,
                warm_query_s=[float(history['time_s'][t]) for t in sorted(openings)[1:]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("qualify","score"))
    parser.add_argument("--arm", choices=ARMS + ("geometry_attention","native_cost_return"))
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--cost-control", action="store_true")
    parser.add_argument("--timing-control", action="store_true")
    parser.add_argument("--step", type=int, choices=BUDGETS)
    parser.add_argument("--port", type=int, default=33210)
    args = parser.parse_args()
    rows = registered_cases(args.confirmation)
    if args.operation == "score":
        ready=ROOT/"native/paired_reset.ready"
        while not ready.is_file():
            time.sleep(4)
        assert json.loads(ready.read_text())["qualified"]
        from paired_env import start, WithheldReset
    else:
        from native_env import start
    env = start(args.port)
    try:
        if args.operation == "qualify":
            qualify(env)
            return
        env.fresh_reset("spatial", 0, 21)
        from benchmark_runtime import NativePolicy
        assert (ROOT/"native/sanity/verified.json").exists()
        snapshot = ROOT/"outputs"/args.arm/f"step{args.step:06d}"
        checkpoint_sha = file_sha(snapshot/"receipt.json")
        package=json.loads((snapshot/"receipt.json").read_text())
        training_hours=float(package["training_device_hours"])
        assert training_hours>=0
        if args.timing_control:
            assert args.arm == "geometry_return" and args.step == 2048
        if args.cost_control:
            assert not args.confirmation and not args.timing_control and args.arm=="native_cost_return" and args.step==2048
            assert "actual_supervised_updates" in package
        elif args.confirmation:
            assert not args.timing_control and args.arm in ("geometry_return","geometry_attention") and args.step==2048
        else:
            assert args.arm in ARMS
        tag = "geometry_return_at_fixed5" if args.timing_control else args.arm
        dataset = "timing_trials" if args.timing_control else "trials"
        if args.confirmation:
            dataset = "confirmation_trials"
        if args.cost_control:
            dataset = "cost_trials"
        destination = ROOT/"native"/dataset/tag/snapshot.name
        destination.mkdir(parents=True, exist_ok=True)
        if args.timing_control:
            policy = NativePolicy.load(snapshot, root=ROOT, schedule="fixed")
        else:
            policy = NativePolicy.load(snapshot, root=ROOT)
        results = {}
        withheld = {}
        for case in rows:
            receipt = destination/(case["id"]+".json")
            withheld_path = destination / "withheld" / (case["id"] + ".json")
            if withheld_path.exists():
                withheld[case["id"]] = json.loads(withheld_path.read_text())
                continue
            if receipt.exists():
                row = json.loads(receipt.read_text())
                assert row["raw_sha256"] == file_sha(receipt.with_suffix(".npz"))
                assert row["checkpoint_sha256"] == checkpoint_sha and row["case_id"] == case["id"]
            else:
                capture = None
                geometry_path = None
                observer = nullcontext()
                primary_final = dataset == "trials" and args.step == 2048
                trace_geometry = (primary_final and tag == "geometry_return" and
                                  case["id"] in ("spatial_t00_i17", "spatial_t00_i43"))
                if primary_final and (case["id"] == "spatial_t00_i17" or trace_geometry):
                    capture = ROOT / "native/gallery" / tag / (case["id"] + ".npz")
                if trace_geometry:
                    from geometry_tap import capture as observe_geometry
                    geometry_path = capture.with_suffix(".geometry.npz")
                    geometry_path.parent.mkdir(parents=True, exist_ok=True)
                    observer = observe_geometry(policy, case, checkpoint_sha, geometry_path)
                try:
                    with observer:
                        row = rollout(env, policy, case, destination, checkpoint_sha, capture)
                except WithheldReset as exc:
                    evidence = Path(str(exc))
                    withheld[case["id"]] = dict(case=case, checkpoint_sha256=checkpoint_sha,
                                                policy_actions=0, policy_queries=0,
                                                source=str(evidence.relative_to(ROOT)), sha256=file_sha(evidence))
                    withheld_path.parent.mkdir(parents=True, exist_ok=True)
                    write(withheld_path, withheld[case["id"]])
                    print(case["id"], "withheld before the first policy query", flush=True)
                    continue
                if geometry_path is not None:
                    row["geometry_sha256"] = file_sha(geometry_path)
                row.update(family="pi05", arm=tag, step=args.step, seed=11, gpu_hours=training_hours,
                           actual_supervised_updates=package.get("actual_supervised_updates",args.step))
                write(receipt, row)
                print(case["id"], "seconds", round(row["elapsed_s"],2), flush=True)
            results[case["id"]] = row["raw_sha256"]
        manifest = dict(cases=len(results), files=results, checkpoint_sha256=checkpoint_sha,
                        registry_sha256=CONFIRMATION if args.confirmation else REGISTRATION)
        if withheld:
            manifest["withheld"] = withheld
            write(destination / "incomplete.json", manifest)
        else:
            write(destination / "verified.json", manifest)
    finally:
        env.close()


if __name__ == "__main__":
    main()
