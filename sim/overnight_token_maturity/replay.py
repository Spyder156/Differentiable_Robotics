"""Export two measured counterfactual ACT histories from the completed maturity study."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import rerun as rr
import rerun.blueprint as bp


ARMS = {"full": "Revise earlier slots", "mature_prefix": "Prefix-mask earlier slots after tick 20"}
COMMANDS = ("dx", "dy", "dz", "rx", "ry", "rz", "gripper")
STATE = ("x_m", "y_m", "z_m", "axis_angle_x", "axis_angle_y", "axis_angle_z", "left_finger_m", "right_finger_m")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blueprint():
    def both(view, part):
        return bp.Horizontal(*(view(origin=f"/{arm}/{part}", name=label) for arm, label in ARMS.items()))

    return bp.Blueprint(
        bp.Vertical(
            bp.Horizontal(bp.TextDocumentView(origin="/guide", name="Experiment and replay guide"),
                          both(bp.Spatial2DView, "camera"), column_shares=[1, 2]),
            bp.Tabs(bp.TimeSeriesView(origin="/comparison", name="Common prefix and command divergence"),
                    both(bp.TimeSeriesView, "goal"), both(bp.TimeSeriesView, "commands"),
                    both(bp.TimeSeriesView, "state"), both(bp.TensorView, "memory"),
                    both(bp.TensorView, "proposal"), both(bp.TensorView, "source_ticks"),
                    active_tab=0),
            row_shares=[3, 2]),
        bp.TimePanel(timeline="control_tick", expanded=True, fps=20), collapse_panels=True)


def scalar(rec, path, ticks, values):
    ticks = np.asarray(ticks, dtype=np.int64)
    rec.send_columns(path, indexes=[rr.TimeColumn("control_tick", sequence=ticks),
                                     rr.TimeColumn("native_time", duration=ticks / 20)],
                     columns=rr.Scalars.columns(scalars=np.asarray(values, dtype=float)))


def set_tick(rec, tick):
    rec.set_time("control_tick", sequence=int(tick))
    rec.set_time("native_time", duration=int(tick) / 20)


def export_arm(rec, name, source):
    path = "/" + name
    for tick, image in zip(source["frames"], source["rgb"], strict=True):
        set_tick(rec, tick)
        rec.log(path + "/camera", rr.Image(image))
    n = len(source["a"])
    ticks = np.arange(n)
    state = np.vstack((source["q"], source["end_state"]))
    for j, axis in enumerate(STATE):
        scalar(rec, f"{path}/state/{axis}", np.arange(n + 1), state[:, j])
    for j, axis in enumerate(COMMANDS):
        scalar(rec, f"{path}/commands/{axis}", ticks, source["a"][:, j])
    scalar(rec, path + "/goal/all_clauses_satisfied", np.arange(n + 1), source["clauses"].all(1))
    for tick, memory, plan, slots in zip(source["launch"], source["memory"], source["proposal"],
                                          source["observation_ticks"], strict=True):
        set_tick(rec, tick)
        rec.log(path + "/memory", rr.Tensor(memory.astype("f"), dim_names=["Window slot", "ACT coordinate"]))
        rec.log(path + "/proposal", rr.Tensor(plan.astype("f"), dim_names=["Future command", "Motor axis"]))
        rec.log(path + "/source_ticks", rr.Tensor(slots, dim_names=["Window slot"]))


def export_case(root, output, rows, change):
    # First in a stable ordering, conditioned on the reported direction of the outcome.
    candidates = [r for r in rows if r["full"]["goal"] - r["mature_prefix"]["goal"] == change]
    r = min(candidates, key=lambda x: (x["suite"], x["task"], x["init"], x["seed"]))
    tag = f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}"
    files = {arm: root / "native" / f"{tag}_{arm}_{r['seed']}.npz" for arm in ARMS}
    data = {}
    for arm, path in files.items():
        with np.load(path) as z:
            data[arm] = dict(z)
    a, b = data.values()
    assert np.array_equal(a["start"], b["start"])
    for key in ("q", "img", "z"):
        assert np.array_equal(a[key][:21], b[key][:21]), key
    assert np.array_equal(a["a"][:20], b["a"][:20])
    n = min(len(a["a"]), len(b["a"]))
    distances = np.linalg.norm(a["a"][:n].astype("f") - b["a"][:n].astype("f"), axis=1)
    first = int(np.flatnonzero(distances)[0])
    assert first == 20
    for zs in (a, b):
        assert np.array_equal(zs["launch"][:3], [0, 10, 20])
        assert np.array_equal(zs["observation_ticks"][2], np.arange(9, 21))
    assert np.array_equal(a["normal_current"][2], b["normal_current"][2])
    assert np.array_equal(a["memory"][2, -1], b["memory"][2, -1])
    assert np.array_equal(a["source_full_plan"][2], b["source_full_plan"][2])
    slot_rms = np.sqrt(((a["memory"][2].astype("f") - b["memory"][2].astype("f")) ** 2).mean(1))
    assert slot_rms[:-1].max() > 0 and slot_rms[-1] == 0

    instruction = str(a["task_name"])
    rec = rr.RecordingStream("Mecka · ACT memory revision")
    layout = blueprint()
    temporary = output.with_suffix(".part.rrd")
    rec.save(temporary, default_blueprint=layout)
    rec.send_blueprint(layout)
    outcomes = ", ".join(f"{ARMS[key]} {'succeeds' if bool(z['success']) else 'times out'} at tick {int(z['steps'])}"
                         for key, z in data.items())
    guide = (f"# {instruction}\n\n{outcomes}.\n\n"
             "Scrub to tick 20 (1.0 s). Both robots have issued 20 identical commands. The first differing plan uses "
             "the same twelve real observations from ticks 9–20 and the identical newest token. Full attention updates "
             "the 11 older slots using later observations inside the current window; prefix masking gives each older "
             "slot only itself and earlier observations in that window. The shared action decoder reads those slots.\n\n"
             "Exterior pictures are the actual recorded frames at ticks 0, 8, 16, … and the final tick. The last "
             "recorded picture stays on display between captures and after termination. State is measured at each tick; "
             "commands are applied from that tick. Motor memory, window times and the full 20-command proposal "
             "are recorded at every plan request. Only the first ten commands are issued before the next request.\n\n"
             f"Suite {r['suite']} · task {r['task']} · initialization {r['init']} · training seed {r['seed']}. "
             f"Example chosen by case order among {len(candidates)} histories showing this outcome direction.")
    rec.log("/guide", rr.TextDocument(guide, media_type="text/markdown"), static=True)
    for arm, source in data.items():
        export_arm(rec, arm, source)
    scalar(rec, "/comparison/applied_command_L2_gap", np.arange(n), distances)
    scalar(rec, "/comparison/change_mask_enabled", np.arange(n), np.arange(n) >= 20)
    for i, label in enumerate(("revised", "prefix_masked")):
        z = (a, b)[i]
        scalar(rec, "/comparison/" + label + "_native_goal", np.arange(len(z["clauses"])), z["clauses"].all(1))
    rec.flush()
    rec.disconnect()
    subprocess.run(["rerun", "rrd", "verify", str(temporary)], check=True)
    temporary.replace(output)
    return dict(case=tag, seed=r["seed"], cohort=r["cohort"], instruction=instruction,
                selected_from=len(candidates), first_changed_control=first, equal_first_controls=20,
                native_hz=20, memory_slot_rms_at_first_fork=slot_rms.tolist(),
                trace={arm: {"filename": path.name, "sha256": digest(path), "commands": len(data[arm]["a"]),
                             "rgb_ticks": data[arm]["frames"].tolist(), "goal": bool(data[arm]["success"])}
                       for arm, path in files.items()},
                recording=output.name, bytes=output.stat().st_size, sha256=digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert (args.root / "verified.json").is_file()
    rows = json.loads((args.root / "outcomes.json").read_text())
    cases = [export_case(args.root, args.output / f"mature-memory-{label}.rrd", rows, sign)
             for label, sign in (("rescue", 1), ("reversal", -1))]
    receipt = {"source": digest(Path(__file__)), "selection": "First suite/task/init/seed in each outcome direction", "cases": cases}
    (args.output / "mature-memory-replays.json").write_text(json.dumps(receipt, indent=2) + "\n")
