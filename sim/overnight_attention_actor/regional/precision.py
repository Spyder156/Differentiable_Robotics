"""Factor camera arithmetic and feature storage on identical, verified native motion."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from native import array_hash, atomic_json
from paired_camera import FullSensors, profile
from register import sha


def metrics(x):
    summary = profile(x)
    return {key: value for key, value in summary.items() if key not in ("turn", "speed")}


@torch.inference_mode()
def encode(camera, frames):
    images = [
        np.asarray(Image.fromarray(frame).resize((224, 224), Image.Resampling.BICUBIC))
        for frame in frames
    ]
    n = len(images)
    images.extend([images[-1]] * (8 - n))
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().cuda().float() / 255
    out = {}
    for precision in ("bf16", "fp32"):
        raw, v1c = camera.tensors(x, precision)
        out[precision] = [a[:n].cpu().numpy() for a in (raw, v1c)]
    return out


def trial(root, camera, env, case):
    tag = f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}"
    source = root / "native" / (tag + "_raw_11.npz")
    with np.load(source) as f:
        actions, q, image_hash = f["a"], f["q"], f["img"]
        initial, terminal, success = f["start"], str(f["end"]), bool(f["success"])
    obs = env.fresh_reset(case["suite"], case["task"], case["init"])
    same_start = np.array_equal(initial, [
        env.fingerprint(), array_hash(obs["img"]), array_hash(obs["wrist"]), array_hash(obs["state"])
    ])
    match_rgb, match_state, images = [], [], []
    features = {name: [[], []] for name in ("fp32", "bf16")}
    for tick, action in enumerate(actions):
        images.append(obs["img"])
        match_rgb.append(array_hash(images[-1]) == image_hash[tick])
        match_state.append(np.array_equal(obs["state"], q[tick]))
        if len(images) == 8 or tick == len(actions) - 1:
            for mode, rows in encode(camera, images).items():
                for chunks, value in zip(features[mode], rows):
                    chunks.append(value)
            images.clear()
        obs.update(env.step(action))
    same_end = env.fingerprint() == terminal and bool(obs["success"]) == success
    summary = {}
    with np.load(root / "paired_camera" / (tag + ".npz")) as original:
        for mode, outputs in features.items():
            for sensor, chunks in zip(("raw", "v1c"), outputs):
                value = np.concatenate(chunks)
                cast = value.astype(np.float16)
                summary[mode + "_" + sensor] = {
                    "fp32_storage": metrics(value),
                    "fp16_storage": metrics(cast),
                }
                if mode == "bf16":
                    comp = cast - original["full_" + sensor]
                    summary[mode + "_" + sensor]["original_max_absolute_error"] = float(np.abs(comp).max())
    return dict(case=case, steps=len(actions), same_start=bool(same_start), same_end=bool(same_end),
                same_front_tips=int(np.sum(match_rgb)), same_state_tips=int(np.sum(match_state)),
                all_match=bool(same_start and same_end and all(match_rgb) and all(match_state)),
                canonical_native=sha(source), summary=summary)


def run(root):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = root / "paired_camera" / "precision"
    study.mkdir(exist_ok=True)
    parent = root / "paired_camera" / "protocol.json"
    cases = json.loads(parent.read_text())["cases"]
    design = dict(cases=cases, parent_protocol=sha(parent), code=sha(Path(__file__)),
                  cohorts="Previously evaluated eight fixed native tapes. This precision diagnosis was added after inspecting original BF16 path measurements.",
                  factors=["BF16-autocast or FP32 ViT plus output heads, TF32 disabled", "FP32 or FP16 stored values", "same source camera, actions, native tip images and measured state at each step"],
                  intended_readout="Median adjacent velocity angle and relative acceleration per episode, over all available controls. Task outcomes do not change in a fixed action replay.")
    lock = study / "protocol.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == design
    else:
        atomic_json(lock, design)
    sys.path.insert(0, str(root / "inputs"))
    from sim_client import Sim
    camera = FullSensors(root)
    env = Sim(port=22701, server=str(root / "inputs/server.py"), log=str(root / "logs/precision_server.log"))
    try:
        for case in cases:
            tag = f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}"
            dest = study / (tag + ".json")
            if not dest.exists():
                record = trial(root, camera, env, case)
                atomic_json(dest, record)
                print(tag, record["steps"], record["all_match"], flush=True)
    finally:
        env.close()
    records = [json.loads(p.read_text()) for p in sorted(study.glob("*_t*_i*.json"))]
    assert len(records) == len(cases)
    def aggregate(rows):
        keys = ("bf16_raw", "bf16_v1c", "fp32_raw", "fp32_v1c")
        return {key: {storage: {
            metric: float(np.median([r["summary"][key][storage][metric] for r in rows]))
            for metric in ("median_turn", "acceleration_to_speed", "speed_median")
        } for storage in ("fp32_storage", "fp16_storage")} for key in keys} if rows else {}
    atomic_json(study / "summary.json", dict(traces=len(records), exact=sum(r["all_match"] for r in records),
                all_cases=aggregate(records), exact_only=aggregate([r for r in records if r["all_match"]]),
                max_reencoded_error=max(r["summary"][k]["original_max_absolute_error"] for r in records for k in ("bf16_raw", "bf16_v1c"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
