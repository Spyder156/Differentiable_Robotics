"""Falsify visual-feedback dependence using paired native, teacher-actuated histories."""
import argparse
import hashlib
import io
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np


WINDOWS = ((0, 8), (8, 32), (32, 64), (64, 128))
SOURCES = ("observed", "onset", "other_layout")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(root):
    original = json.loads((root / "protocol.json").read_text())
    groups = defaultdict(list)
    for row in original["rows"]:
        if row["split"] == "test":
            for stage in ("early", "late"):
                groups[(row["task_name"], row["mode"], stage)].append(row["id"])
    pairs = [{"task": task, "condition": mode, "stage": stage, "ids": sorted(ids)}
             for (task, mode, stage), ids in sorted(groups.items())]
    assert len(pairs) == 90 and all(len(p["ids"]) == 2 for p in pairs)
    target = root / "intent/camera_use_protocol.json"
    spec = dict(pairs=pairs, windows=WINDOWS, sources=SOURCES,
                motor=sha(root / "intent/models/option11.pt"), code=sha(Path(__file__)),
                original=sha(root / "protocol.json"),
                dose="All native measured histories of supplied recovery. Change only post-invocation exterior feature rows. Preserve observed invocation memory, instruction, past applied actions, pose, and time. Donor is the other official test layout for this same task, physical condition and opportunity, indexed at equal elapsed native tick. Truncate comparisons to common observed coverage and 128 controls.",
                analysis="Within each interval, average measured action error within a trajectory first. Compare against its own observed-camera predictions. CIs resample all contributing task IDs. No outcome or error-based exclusions. This is a retrospective diagnostic on reference-executed trajectories, without a closed-loop camera intervention.")
    target.write_text(json.dumps(spec, indent=2) + "\n")


def send_packet(root, stream):
    spec = json.loads((root / "intent/camera_use_protocol.json").read_text())
    assert spec["motor"] == sha(root / "intent/models/option11.pt")
    with tarfile.open(fileobj=stream, mode="w|") as tar:
        for i, pair in enumerate(spec["pairs"]):
            arrays = {"task": pair["task"], "stage": pair["stage"], "ids": pair["ids"]}
            for j, rid in enumerate(pair["ids"]):
                path = root / "test/sealed" / (rid + "_" + pair["stage"] + "_retry.npz")
                with np.load(path) as row:
                    for key in ("z", "q", "prev", "ticks", "fork", "a", "task_index"):
                        arrays[f"{j}_{key}"] = row[key]
            data = io.BytesIO()
            np.savez_compressed(data, **arrays)
            entry = tarfile.TarInfo(f"pair_{i:03d}.npz")
            entry.size = data.tell()
            data.seek(0)
            tar.addfile(entry, data)


def run(root):
    import torch
    sys.path.insert(0, str(root / "actor"))
    from native import read_actor
    from intention import load
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12)
    actor = read_actor(root / "bidi_11.pt")
    token = load(root / "option/option11.pt")
    with np.load(root / "inputs/text_clip.npz") as f:
        langs = ((f["tokens"] * f["mask"][..., None]).sum(1) / f["mask"].sum(1)[:, None])
    device = lambda x: torch.as_tensor(x, device="cuda")
    records = []
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as tar, torch.inference_mode():
        for member in tar:
            with np.load(io.BytesIO(tar.extractfile(member).read())) as s:
                for j, other in ((0, 1), (1, 0)):
                    rid = str(s["ids"][j])
                    f, g = int(s[f"{j}_fork"]), int(s[f"{other}_fork"])
                    row = {"id": rid, "task": str(s["task"]), "stage": str(s["stage"]), "start": f,
                           "donor": str(s["ids"][other]), "donor_start": g, "windows": {}}
                    records.append(row)
                    if min(f, g) < 0:
                        continue
                    z = s[f"{j}_z"]; donor = s[f"{other}_z"]; full_a = s[f"{j}_a"]
                    n = min(len(z)-f, len(donor)-g, 128)
                    if n <= 0:
                        continue
                    observed = device(z)
                    q = device(s[f"{j}_q"]); prev = device(s[f"{j}_prev"]); ticks = device(s[f"{j}_ticks"])
                    when = np.r_[f, np.arange((f//10+1)*10, f+n, 10)]
                    ix = np.maximum(0, when[:, None] + np.arange(-11, 1)[None])
                    times = device(when); ix_t = device(ix)
                    lang = device(langs[int(s[f"{j}_task_index"])]).float()[None].expand(len(times), -1)
                    preds = {}
                    for method in SOURCES:
                        history = observed[ix_t].clone()
                        if method != "observed":
                            changed = ix > f
                            replacement = observed[f] if method == "onset" else device(donor[g + ix[changed] - f])
                            history[device(changed)] = replacement
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            memory = actor.mix(history.float(), q[ix_t], prev[ix_t], ticks[ix_t], lang)
                            plan, _ = token(actor, memory.half(), memory[:1,-1].half().expand(len(times),-1),
                                            q[times], q[f:f+1].expand(len(times),-1), prev[times], times-f)
                            plan = actor.native(plan.float()).cpu().numpy()
                        preds[method] = np.concatenate([p[:min(f+n, (t//10+1)*10)-t] for t,p in zip(when,plan)])
                        assert len(preds[method]) == n
                    target = full_a[f:f+n]; baseline = preds["observed"]
                    for method in SOURCES[1:]:
                        # These controls come from the same invocation, before a new frame can affect its plan.
                        assert np.array_equal(preds[method][:min(n, 10-f%10)], baseline[:min(n, 10-f%10)])
                    for lo, hi in WINDOWS:
                        if lo >= n: continue
                        sl = slice(lo, min(n, hi)); block = {}
                        for method, pred in preds.items():
                            block[method] = dict(arm_error=float(abs(pred[sl,:6]-target[sl,:6]).mean()),
                                                 jaw_error=float(((pred[sl,6]>0)!=(target[sl,6]>0)).mean()),
                                                 arm_changed=float(abs(pred[sl,:6]-baseline[sl,:6]).mean()),
                                                 jaw_changed=float((pred[sl,6]!=baseline[sl,6]).mean()))
                        row["windows"][str(lo)] = block
    assert len(records) == 180
    print(json.dumps({"rows": records, "motor": sha(root / "option/option11.pt")}, separators=(",", ":")))


def score(root):
    work = root / "intent"
    result = json.loads((work/"camera_use_rows.json").read_text())
    protocol = json.loads((work/"camera_use_protocol.json").read_text())
    assert result["motor"] == protocol["motor"]
    out = {"protocol": sha(work/"camera_use_protocol.json"), "records": sha(work/"camera_use_rows.json"), "windows": {}}
    rng = np.random.default_rng(73361)
    for lo, hi in WINDOWS:
        records = [r for r in result["rows"] if str(lo) in r["windows"]]
        tasks = sorted({r["task"] for r in records}); block = {}
        for method in SOURCES:
            rows = [r["windows"][str(lo)][method] for r in records]
            values = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
            for key in ("arm_error", "jaw_error"):
                means = [np.mean([r["windows"][str(lo)][method][key]-r["windows"][str(lo)]["observed"][key]
                                  for r in records if r["task"]==task]) for task in tasks]
                ci = np.quantile(rng.choice(means, (10000,len(tasks)), replace=True).mean(1), [.025,.975])
                values[key+"_delta_taskmean"] = float(np.mean(means))
                values[key+"_delta_task95"] = ci.tolist()
            block[method] = values
        out["windows"][str(lo)] = dict(end=hi, trajectories=len(records), instructions=len(tasks), conditions=block)
    (work/"camera_use.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["register","stream","infer","score"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode=="register": register(args.root)
    elif args.mode=="stream": send_packet(args.root, sys.stdout.buffer)
    elif args.mode=="infer": run(args.root)
    else: score(args.root)
