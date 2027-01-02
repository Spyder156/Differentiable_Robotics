"""Replay the learned ACT motor with a geometry-blind variable decision schedule."""
import time
from pathlib import Path

import torch

from engine import load, read, wait
from fit import R, dump, sha
from physical import collect, init_pool


def neutral_score(states, due, age, remaining):
    # The original sampler adds the same combinatorial log-odds after this call.
    return states.new_zeros(states.shape[0])


def main():
    dest = R / "neutral_clock"
    for folder in ("logs", "profiles", "runs"):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    wait(R / "wide/native_complete.json")
    # The earlier job publishes its receipt just before it closes its engines.
    for _ in range(120):
        listeners = {int(line.split()[1].split(":")[-1], 16)
                     for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
                     if line.split()[3] == "0A"}
        if listeners.isdisjoint(range(33820, 33828)):
            break
        time.sleep(1)
    else:
        raise RuntimeError("The preceding simulator pool has not closed")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = R / "models/geometry_return_40000.pt"
    wide_roster = R / "wide/roster.json"
    roster = read(wide_roster)["cases"]
    locked = dict(checkpoint=sha(weights), roster=sha(wide_roster),
                  protocol=sha(dest / "code/neutral_protocol.json"))
    assert len(roster) == 80 and locked["checkpoint"] == read(R / "wide/weight_lock.json")["weights"]["geometry_return"]
    lock = dest / "weight_lock.json"
    if lock.exists() and read(lock) != locked:
        raise ValueError("Actor or roster changed after enrollment")
    dump(lock, locked)
    goal_ids = read(R / "stats.json")["goals"]
    actor = load(weights)
    actor.clock = neutral_score
    pool, engines = init_pool(8, base_port=33920, evidence_root=dest)
    try:
        for start in range(0, len(roster), len(engines)):
            if (R / "drain").exists():
                raise SystemExit("Scoped worker drain")
            out = dest / "runs"
            missing = [c for c in roster[start:start + len(engines)] if not (out / (c["id"] + ".json")).exists()]
            if missing:
                collect(actor, missing, engines[:len(missing)], pool, 2, "neutral_held", out,
                        locked["checkpoint"], goal_ids)
    finally:
        list(pool.map(lambda sim: sim.close(), engines))
        pool.shutdown()
    dump(dest / "native_complete.json", dict(held=80, completed_epoch=time.time()))


if __name__ == "__main__":
    main()
