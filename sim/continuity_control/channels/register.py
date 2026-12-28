"""Freeze the fixed-weight arm-versus-gripper camera intervention."""
from pathlib import Path
import hashlib
import json
import sys

CONDITIONS = ("ema_ema", "raw_ema", "ema_raw", "raw_raw")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(root):
    study = root / "channels"
    cases = [dict(suite=s, task=t, init=i, seed=seed)
             for seed, indices in [(11, (7, 39)), (22, (7,))]
             for t in (0, 2, 5, 8) for s in ("spatial", "object", "goal") for i in indices]
    protocol = dict(
        cases=cases, conditions=CONDITIONS,
        source={f: sha(study / "code" / f) for f in ("register.py", "run.py", "server.py", "native_probe.py")},
        motor={str(s): sha(root / "inputs" / f"ema_{s}.pt") for s in [11,22]},
        prior_protocol=sha(root / "design.json"),
        physical_endpoint="Native LIBERO success under the original horizon. Primary fixed EMA-trained ACT seed11 (24), replicate seed22 (12); 12 familiar task IDs, new initial indices 7/39 in this bandwidth study.",
        interventions="Each real observation generates two six-frame readings from the same trial: unfiltered DINO and uninterrupted causal quarter-rate EMA. The same frozen ACT produces both ordered plans per ten steps. From those two predictions assemble the six arm coordinates using the first named stream and the binary gripper using the second. All four conditions make two actual calls and apply the first ten commands. Feed the actually applied hybrid command back to both histories. No object, contact or future signal reaches either proposal.",
        paired_comparisons="Primary effect of replacing only arm EMA by raw at EMA jaw (raw_ema - ema_ema), parallel effect only jaw at EMA arm (ema_raw - ema_ema), paired difference of those single-channel effects. Also report full 2x2 average marginal effects, interaction, coherent endpoints, gains/losses and task-cluster bootstrap separately by seed.",
        trajectory="Archive both candidates at every query, applied controls, measured states, camera digests, sampled RGB and exact fingerprints. Check all 6 condition pairs remain identical through first applied action difference; include same-input proposal identity on shared histories. Compare event timing measured in native ticks; report missing events separately. No episode alignment/interpolation.",
        acquisition="Ground truth requested only at episode end: the terminal free objects are the subjects of on/in BDDL placement predicates. Contact requires a collision with that named object's geoms, grasp requires both official fingerpads simultaneously, held lift additionally requires the SAME object to exceed reset z by 25mm while bilaterally grasped at that same tick. True final task success is separate. Record full per-object side contacts, signed pad distances and poses; fixture-only goals reported separately. No object annotation inferred from language.",
        provenance="These new 144 paired episodes were registered after the three earlier source/readout studies. The new states do not repeat any of their frozen indices. Initial-calibration canonical reference is separately checked against saved seed11 EMA raw and EMA runs. No task tuning.")
    path = study / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(protocol))
    else:
        path.write_text(json.dumps(protocol, indent=2) + "\n")

if __name__ == "__main__":
    register(Path(sys.argv[1]))
