"""Replay the same policy's actual pre-displacement or opposite-sign launch times on identical scenes."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from anticipation import AnticipatingExpert
from native import Sim, execute, sha


SOURCE = Path("/workspace/fair_anticipation")
OUT = Path("/workspace/fair_motion_tapes")


def main(lane, lanes):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    os.environ["BASE_SIM_SERVER"] = str(SOURCE / "sim_server.py")
    cases = json.loads((SOURCE / "native_protocol.json").read_text())["stress"]["cases"]
    env = Sim(29534 + lane, venv="/opt/aktok_recovery_sim/venv/bin/python",
              server=str(SOURCE / "stress_server.py"), log=str(OUT / f"engine{lane}.log"))
    try:
        for seed in (11, 22, 33):
            directory = f"step9600_seed{seed}"
            original = SOURCE / "native" / directory
            dest = OUT / "native" / directory
            dest.mkdir(parents=True, exist_ok=True)
            for mode in ("turn", "direct"):
                weights = SOURCE / "runs" / f"{mode}_{seed}" / "step9600.pt"
                receipt = sha(weights)
                model = AnticipatingExpert(mode).cuda().eval()
                model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu")["weights"])
                for c in cases[lane::lanes]:
                    prefix = c["id"].rsplit("_", 1)[0]
                    live_path = original / f"{c['id']}_{mode}_live.npz"
                    for arm, suffix in (("clean", "nominal"), ("opposite", "yneg" if c["dy"] > 0 else "ypos")):
                        target = dest / f"{c['id']}_{mode}_{arm}.npz"
                        if target.is_file():
                            continue
                        peer = original / f"{prefix}_{suffix}_{mode}_live.npz"
                        with np.load(peer) as tape:
                            assert str(tape["model_sha"]) == receipt
                            calendar = np.zeros(int(tape["steps"]), dtype=bool)
                            calendar[tape["start"]] = True
                        row = execute(model, env, c, arm, None, calendar=calendar)
                        cuts = np.asarray(row["start"])
                        n = min(row["steps"], len(calendar))
                        assert np.array_equal(cuts[cuts < n], np.flatnonzero(calendar[:n]))
                        with np.load(live_path) as live:
                            assert str(live["model_sha"]) == receipt
                            reset_same = np.array_equal(row["initial"], live["initial"])
                            assert row["initial"][0] == live["initial"][0]
                            pulse = json.loads(row["movement"])["first_changed_observation"]
                            prefix_same = (reset_same and np.array_equal(row["a"][:pulse], live["a"][:pulse])
                                           and np.array_equal(row["signatures"][:pulse+1], live["signatures"][:pulse+1]))
                        tmp = target.with_suffix(".part")
                        with tmp.open("wb") as f:
                            np.savez_compressed(f, **row, model_sha=receipt, donor_sha=sha(peer),
                                                exact_reset=reset_same, exact_through_pulse=prefix_same,
                                                observed_support=len(calendar), donor_name=peer.name, live_sha=sha(live_path))
                        tmp.replace(target)
                        print("saved", target.name, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))

