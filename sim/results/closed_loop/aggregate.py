"""Closed-loop success table from the sim_eval JSONs (per suite, per method), plus mean steps and chunk lengths."""
import json, glob, os, numpy as np
names = {"tok6_dest_turns_p01": "motion tokens (ours): turn cuts + destination decoder", "tok6_dest_fixed25": "fixed 25 + destination decoder", "tok6_dest_fixed10": "fixed 10 + destination decoder", "tok6_slot_fixed10": "fixed 10, open-loop chunk (ACT/pi0.5 style)"}
rows = {}
for f in sorted(glob.glob("tok6_*.json")):
    J = json.load(open(f)); R = J["results"]; run = J["run"]; suites = sorted(set(r["suite"] for r in R))
    rows[run] = dict(name=names.get(run, run), n_tasks=len(R), per_suite={s: float(np.mean([r["success"] for r in R if r["suite"] == s])) for s in suites}, overall=float(np.mean([r["success"] for r in R])),
                     mean_steps=float(np.mean([r["mean_steps"] for r in R])), mean_chunk_len=float(np.mean([r["mean_chunk_len"] for r in R])), n_per_task=R[0]["n"], per_task={f"{r['suite']}/{r['task']}": r["success"] for r in R})
json.dump(rows, open("summary.json", "w"), indent=1)
suites = sorted({s for r in rows.values() for s in r["per_suite"]})
print(f"{'method':52s} | " + " | ".join(f"{s:8s}" for s in suites) + " | overall | tasks | steps | chunk len")
for run, r in rows.items(): print(f"{r['name']:52s} | " + " | ".join(f"{r['per_suite'].get(s, float('nan')):8.3f}" for s in suites) + f" | {r['overall']:7.3f} | {r['n_tasks']:5d} | {r['mean_steps']:5.0f} | {r['mean_chunk_len']:5.1f}")
