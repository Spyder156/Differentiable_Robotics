"""Test the response to changed object evidence with identical code, age and robot input."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from model import IntentMotor
from native_env import rgb56
from pixel_actor import HISTORY


def photograph(x):
    return np.stack([rgb56(view) for view in x])


@torch.inference_mode()
def case(m, packet):
    t = int(packet["tick"])
    age = t % 10
    assert 0 < age < 10
    base = torch.from_numpy(packet["states"]).float()
    past = torch.from_numpy(packet["views"][-HISTORY:]).clone()
    q = torch.from_numpy(packet["robot"][-HISTORY:]).float()[None]
    prev = torch.from_numpy(packet["previous"][-HISTORY:]).float()[None]
    goal = torch.from_numpy(packet["lang"]).float()[None]
    held = photograph(packet["held"])
    # Exactly the training-time 1px nuisance at the network's 56px input resolution.
    shifted = np.concatenate((held[:, :, :1], held[:, :, :-1]), axis=2)
    images = dict(live=photograph(packet["live"]), held=held, left=photograph(packet["left_behind"]),
                  sham=photograph(packet["sham"]), shift=shifted)
    z = m.mix(base[None])[0]
    code, plan = m.open(z[-age-1])
    out = {}
    for k, pair in images.items():
        x = past.clone()
        x[-1] = torch.from_numpy(pair)
        front, wrist = m.parent.frame_tokens(x[None, :, 0], x[None, :, 1])
        feature = m.parent.encode_tokens(front, wrist, q, prev, goal)[0, -1]
        if k == "live":
            torch.testing.assert_close(feature, base[-1], atol=3e-5, rtol=3e-5)
        # All variants share exactly the same prefix, issued intention, plan and age.
        changed = base.clone()
        changed[-1] = feature
        serial = m.mix(changed[None])[0]
        triple = serial[[-5, -3, -1]]
        turn = normalize(triple[2]-triple[1], dim=0) - normalize(triple[1]-triple[0], dim=0)
        live = m.native(m.execute(code, serial[-1], age, plan, "intention"))
        queued = m.native(m.execute(code, serial[-1], age, plan, "command"))
        out[k] = (serial[-1], turn, live, queued, m.energy(triple, code))
    diffs = {}
    for k in ("left", "shift", "sham", "live"):
        state, turn, act, queue, hazard = (v-w for v,w in zip(out[k],out["held"]))
        assert torch.equal(queue, torch.zeros_like(queue))
        diffs[k] = dict(state_rms=float(state.square().mean().sqrt()), turn_distance=float(turn.norm()),
                        arm_mae=float(act[:6].abs().mean()), jaw_changed=bool(act[6]),
                        gate_change=float(hazard),cut_flipped=bool((out[k][-1]>m.threshold)!=(out["held"][-1]>m.threshold)),
                        action_delta=act.tolist(), turn_delta=turn.tolist())
    return dict(tick=t, age=age, object=str(packet["name"]), task=str(packet["instruction"]),
                observation_changed=bool(np.any(images["left"]!=held)), diffs=diffs)


def main(folder, weights, output):
    torch.set_num_threads(1)
    records = sorted(folder.glob("*_*.json"))
    expected = 12 if folder.name=="mug_evidence" else 80
    if len(records) != expected:
        raise ValueError(f"Expected every source acquisition receipt; found {len(records)}")
    qualified = []
    for file in records:
        receipt = json.loads(file.read_text())
        if receipt["recorded"]:
            path = file.with_suffix(".npz")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
            qualified.append(path)
    result = dict(enrolled=len(records), qualified=len(qualified), models={})
    for weight in weights:
        model = IntentMotor.load(weight, device="cpu")
        rows = []
        for path in qualified:
            with np.load(path, allow_pickle=False) as packet:
                rows.append(dict(case=path.stem, **case(model,packet)))
        summary = {}
        for name in ("left", "shift", "sham", "live"):
            grouped = {}
            for row in rows:
                grouped.setdefault(row["task"], []).append(row["diffs"][name])
            summary[name] = {metric:float(np.mean([np.mean([x[metric] for x in group]) for group in grouped.values()]))
                             for metric in ("state_rms","turn_distance","arm_mae","jaw_changed","cut_flipped")}
        result["models"][weight.stem] = dict(sha256=hashlib.sha256(weight.read_bytes()).hexdigest(), macro=summary, rows=rows)
    tmp=output.with_suffix(".part"); tmp.write_text(json.dumps(result, indent=2, allow_nan=False)); tmp.replace(output)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path); p.add_argument("output", type=Path); p.add_argument("weights", type=Path, nargs="+")
    args=p.parse_args(); main(args.folder,args.weights,args.output)
