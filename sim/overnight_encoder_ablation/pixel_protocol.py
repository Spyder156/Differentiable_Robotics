"""Register identical camera training examples before either objective is optimized."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(2**20):
            h.update(block)
    return h.hexdigest()


def seal(path, value):
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path.exists():
        assert path.read_text() == payload, path
    else:
        tmp = path.with_suffix(".part")
        tmp.write_text(payload)
        tmp.replace(path)


def register(root):
    index = Path("/workspace/aktok/frames224/index.json")
    source = [r for r in json.loads(index.read_text()) if r["task"] >= 10]
    assert len(source) == 1314 and sum(r["T"] for r in source) == 171996
    rng = np.random.default_rng(5271)
    draws = np.empty((6000 * 16, 3), np.int32)
    for i in range(len(draws)):
        episode = source[rng.integers(len(source))]
        stride = rng.integers(1, 5)
        t = episode["start"] + rng.integers(episode["T"] - 2 * stride)
        draws[i] = [t, t + stride, t + 2 * stride]
    schedule = root / "triplets.npy"
    if schedule.exists():
        assert np.array_equal(draws, np.load(schedule))
    else:
        np.save(schedule, draws)
    seal(root / "pixel_protocol.json", dict(
        source_index=digest(index), source_episodes=len(source), source_frames=171996,
        schedule=digest(schedule), seed=5271, optimizer_steps=6000, batch=16,
        motor_validation_in_encoder_source=131, motor_unseen_in_encoder_source=0,
        train_program=digest(root / "code/train_encoder.py"),
        common="Full DINOv2-B, identical pretrained weights and heads at start, centered DINO distillation, covariance and variance regularization, image shift invariance with identical detached scalar per update.",
        ordered="Original v1c ordered triplet straightening and pixel displacement pace targets.",
        static="Drop both temporal targets. Preserve source frames, update order, spatial shift augmentation, exposure and regularizer scaling."
    ))


if __name__ == "__main__":
    register(Path(sys.argv[1]))

