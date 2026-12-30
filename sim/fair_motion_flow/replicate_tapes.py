"""Prospectively compare each clock against its own clean and opposite-displacement times."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from anticipation import AnticipatingExpert
from native import Sim, execute, sha


SOURCE = Path("/workspace/fair_anticipation")
OUT = Path("/workspace/fair_tape_replication")
REGISTERED = json.loads((OUT / "tape_replication.json").read_text())


def case(scene, sign):
    tag = {-1: "yneg", 0: "nominal", 1: "ypos"}[sign]
    return dict(**scene, id=f"{scene['suite']}_t{scene['task']:02d}_i{scene['init']:02d}_{tag}",
                dy=.03*sign, disturbance=tag, exposure="familiar")


def deploy(env, model, receipt, c, arm, dest, donor=None):
    mode = model.mode
    path = dest / f"{c['id']}_{mode}_{arm}.npz"
    if path.is_file():
        return path
    calendar = None
    extra = dict(model_sha=receipt, donor_sha="")
    if donor is not None:
        live_path = dest / f"{c['id']}_{mode}_live.npz"
        with np.load(donor) as tape:
            calendar = np.zeros(int(tape["steps"]), dtype=bool)
            calendar[tape["start"]] = True
        extra.update(donor_name=donor.name, donor_sha=sha(donor), live_sha=sha(live_path), observed_support=len(calendar))
    row = execute(model, env, c, arm, None, calendar=calendar)
    if donor is not None:
        with np.load(live_path) as live:
            t = json.loads(row["movement"])["first_changed_observation"]
            extra["exact_reset"] = np.array_equal(row["initial"], live["initial"])
            extra["exact_through_pulse"] = (extra["exact_reset"] and np.array_equal(row["a"][:t], live["a"][:t])
                                            and np.array_equal(row["signatures"][:t+1], live["signatures"][:t+1]))
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **row, **extra)
    path.with_suffix(".part").replace(path)
    print("saved", path, flush=True)
    return path


def main(lane, lanes):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    os.environ["BASE_SIM_SERVER"] = str(SOURCE / "sim_server.py")
    models = {}
    for key, receipt in REGISTERED["weights"].items():
        mode = key.rsplit("_", 1)[0]
        weights = SOURCE / "runs" / key / "step9600.pt"
        assert sha(weights) == receipt
        model = AnticipatingExpert(mode).cuda().eval()
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu")["weights"])
        models[key] = (model, receipt)
    env = Sim(29564+lane, venv="/opt/aktok_recovery_sim/venv/bin/python",
              server=str(SOURCE/"stress_server.py"), log=str(OUT/f"engine{lane}.log"))
    try:
        for scene in REGISTERED["scenes"][lane::lanes]:
            cases = {s:case(scene, s) for s in (-1, 0, 1)}
            for seed in REGISTERED["seeds"]:
                dest = OUT / "native" / f"step9600_seed{seed}"
                dest.mkdir(parents=True, exist_ok=True)
                for mode in ("turn", "direct"):
                    model, receipt = models[f"{mode}_{seed}"]
                    tapes = {s:deploy(env, model, receipt, cases[s], "live", dest) for s in (0, -1, 1)}
                    for s in (-1, 1):
                        deploy(env, model, receipt, cases[s], "clean", dest, tapes[0])
                        deploy(env, model, receipt, cases[s], "opposite", dest, tapes[-s])
                for s in (-1, 1):
                    deploy(env, *models[f"turn_{seed}"], cases[s], "at10", dest)
                    deploy(env, *models[f"fixed_{seed}"], cases[s], "live", dest)
    finally:
        env.close()


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))

