"""Use identical recorded histories to localize how camera arithmetic changes the frozen motor."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from canonical_batch import CanonicalBF16
from design import ARMS, SEEDS, atomic, sealed, sha
from native import read_actor

METHODS = ("archived", "live_bf16", "live_fp32", "global_fp32", "patches_fp32", "current_fp32", "past_fp32")


def cases(root):
    rows = json.loads((root / "ordered/data/design.json").read_text())["splits"]["validation"]
    chosen = {}
    for row in sorted(rows, key=lambda value: value["id"]):
        chosen.setdefault(row["task"], row)
    assert len(chosen) == 28
    result = []
    for task, row in sorted(chosen.items()):
        with np.load(root / "ordered/data/episodes" / row["file"]) as sample:
            length = len(sample["a"])
        for fraction in (.25, .50, .75):
            end = min(max(round(fraction * length), 12), length - 20)
            result.append(dict(task=task, episode=row["id"], filename=row["file"], tick=end))
    return result


def register(root):
    doc = dict(cases=cases(root), methods=METHODS, program=sha(Path(__file__)),
               study="Use three twelve-observation histories per each of the 28 instructions represented in the 131-episode familiar validation split, from its lowest-ID validation demonstration, at 25%, 50% and 75% of episode length. Compare each frozen motor's ten executed proposal commands under the same applied demonstration action history and state. Half-round all camera inputs. Replace disjoint global and patch channels, or earlier and latest observations, with true full-precision acquisitions. Validation windows were available for historical checkpoint selection. These are conditional proposals on recorded histories without closed-loop physics.",
               protocol=sha(root / "source_batch_protocol.json"))
    target = root / "camera_precision/masks/protocol.json"
    # JSON stores tuple values as lists.
    sealed(target, json.loads(json.dumps(doc)))
    return doc


@torch.inference_mode()
def capture(root, arm):
    protocol = register(root)
    dest = root / "camera_precision/masks" / f"{arm}_histories.npz"
    if dest.exists():
        return
    base = root / arm
    source = Path("/workspace/aktok/frames224")
    lookup = {r["ep"]: r for r in json.loads((source / "index.json").read_text())}
    image = np.load(source / "all_img.npy", mmap_mode="r")
    histories = []
    for case in protocol["cases"]:
        start = lookup[case["episode"]]["start"]
        histories.append(start + np.arange(case["tick"] - 11, case["tick"] + 1))
    indices, back = np.unique(histories, return_inverse=True)
    os.environ["INERTIA_V1C"] = str(root / "weights" / (arm + ".pt"))
    torch.set_float32_matmul_precision("highest")
    camera = CanonicalBF16(base, "v1c")
    codes = {}
    for mode in ("bf16", "fp32"):
        camera.precision = mode
        chunks = [camera.encode(image[idx]) for idx in np.array_split(indices, np.arange(64, len(indices), 64))]
        codes[mode] = np.concatenate(chunks)[back.reshape(-1)].reshape(len(histories), 12, 544)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **codes, ids=histories)
    tmp.replace(dest)


def masked(archive, bf16, fp32):
    global_only = bf16.copy()
    global_only[:, :32] = fp32[:, :32]
    patch_only = bf16.copy()
    patch_only[:, 32:] = fp32[:, 32:]
    current = bf16.copy()
    current[-1] = fp32[-1]
    past = fp32.copy()
    past[-1] = bf16[-1]
    return dict(zip(METHODS, (archive, bf16, fp32, global_only, patch_only, current, past)))


@torch.inference_mode()
def score(root):
    study = root / "camera_precision/masks"
    protocol = register(root)
    torch.set_float32_matmul_precision("highest")
    with np.load(root / "inputs/text_clip.npz") as f:
        language = (f["tokens"] * f["mask"][..., None]).sum(1) / f["mask"].sum(1)[:, None]
    results = {}
    for arm in ARMS:
        with np.load(study / f"{arm}_histories.npz") as f:
            bf16, fp32 = f["bf16"], f["fp32"]
        for seed in SEEDS:
            weight = root / arm / "models" / f"{arm}_{seed}.pt"
            assert json.loads(weight.with_suffix(".json").read_text())["weights"] == sha(weight)
            actor = read_actor(weight)
            plans, expert, input_error = [], [], []
            for index, case in enumerate(protocol["cases"]):
                tick = case["tick"]
                history = slice(tick - 11, tick + 1)
                with np.load(root / arm / "data/episodes" / case["filename"]) as f:
                    archive = f["inertia"][history].reshape(12, 544)
                    q = f["q"][history]
                    prev = f["a"][tick-12:tick]
                    truth = f["a"][tick:tick+10].copy()
                cues = masked(archive, bf16[index], fp32[index])
                rec = []
                for method in METHODS:
                    tensors = [torch.as_tensor(v, device="cuda")[None] for v in
                               (cues[method].astype("f"), q, prev, np.arange(tick-11, tick+1), language[case["task"]].astype("f"))]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        memory = actor.mix(*tensors)
                        command = actor.plan(memory)[0].float()
                    rec.append(actor.native(command)[0, :10].cpu().numpy())
                plans.append(rec)
                expert.append(truth)
                input_error.append([float(np.sqrt(np.mean((cues[k].astype("f") - archive.astype("f"))**2))) for k in METHODS])
            plans, expert = np.stack(plans), np.stack(expert)
            dest = study / f"{arm}_{seed}_plans.npz"
            np.savez_compressed(dest, plans=plans, expert=expert, input_rms=input_error, methods=METHODS)
            summary = {}
            for j, key in enumerate(METHODS):
                ref, live = plans[:, 0], plans[:, j]
                summary[key] = dict(mean_arm_delta=float(np.abs(live[:, :, :6]-ref[:, :, :6]).mean()),
                                    same_full_plan=int(np.all(live==ref, axis=(1,2)).sum()),
                                    differing_jaw=int((live[:,:,6]!=ref[:,:,6]).sum()),
                                    arm_error=float(np.abs(live[:,:,:6]-expert[:,:,:6]).mean()),
                                    jaw_accuracy=float(((live[:,:,6]>0)==(expert[:,:,6]>0)).mean()))
            results[f"{arm}_{seed}"] = dict(checkpoint=sha(weight), record=sha(dest), scores=summary)
            del actor
    atomic(study / "scores.json", dict(histories=len(protocol["cases"]), distinct_instructions=len({case["task"] for case in protocol["cases"]}), controls_per_plan=10,
           protocol=sha(study / "protocol.json"), arms=results))
    (study / "complete").write_text("Two cameras, six fixed motors, identical histories and seven sensor interventions\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command", choices=("register","capture","score"))
    p.add_argument("root", type=Path)
    p.add_argument("--arm", choices=ARMS)
    opt=p.parse_args()
    if opt.command == "register":
        register(opt.root)
    elif opt.command == "capture":
        capture(opt.root,opt.arm)
    else:
        score(opt.root)
