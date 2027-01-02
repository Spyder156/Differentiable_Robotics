"""One local, full-shape gradient check on a single real demonstration and frozen parents."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import action_credit_fit as training
from engine import load
from fit import dump, optim, sha


def run(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    training.BATCH = 2
    registry = json.loads((args.demo_root/"source/episodes.json").read_text())
    case = next(r for r in registry if r["id"] == args.episode and r["split"] == "train")
    stem = args.demo_root/"data"/str(args.episode)
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as d, ThreadPoolExecutor(2) as pool:
        packed = np.memmap(stem.with_suffix(".bin"), mode="r", dtype=np.uint8)
        bank = SimpleNamespace(rows={args.episode:(case["task"], d["q"], d["a"], d["ix"], packed)},
                               pool=pool, parts={"train":[args.episode]})
        batch, ids = training.PairedWindows(bank, expected_episodes=1).sample(1)
    snapshots = {}
    for arm in training.ARMS:
        path = args.model_dir/f"{training.base_arm(arm)}_{args.milestone}.pt"
        checksum = sha(path)
        assert checksum == json.loads(path.with_suffix(".json").read_text())["sha256"]
        actor = load(path)
        optimizer = optim(actor)
        rec = training.update(actor, optimizer, arm, batch, 1)
        snapshots[arm] = dict(**rec, parent=checksum)
        del actor, optimizer
        torch.cuda.empty_cache()
    a,b = snapshots["geometry_detached"],snapshots["geometry_joint"]
    assert a["first_forward"] == b["first_forward"] and a["clock_grad"] == 0 < b["clock_grad"]
    dump(args.output, dict(scope="One local gradient and native shape check; no robot evaluation",
                           hardware=torch.cuda.get_device_name(), windows=ids.tolist(), arms=snapshots,
                           demonstration_actions_sha256=sha(stem.with_suffix(".npz"))))
    print(json.dumps({arm: {"ordered": r["ordered"], "clock_gradient": r["clock_grad"]}
                      for arm,r in snapshots.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo_root", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episode", type=int, default=302)
    parser.add_argument("--milestone", type=int, default=10000)
    run(parser.parse_args())
