"""Mean ± sd over seeds for the matched-count comparisons (seed 0 = tok4_<name>, seeds 1,2 = tok4_<name>_s<seed>)."""
import json, glob, os, numpy as np
groups = {"turns 0.15 (4 chunks)": "tok4_turns_dino_p015", "fixed 37 (4 chunks)": "tok4_fixed_len37", "turns 0.10 (5 chunks)": "tok4_turns_dino", "fixed 25 (6 chunks)": "tok4_fixed_len25"}
out = {}; print(f"{'chunker':24s} seeds | s1 val | s1 held | s2 next val | s2 next held | roll val | roll held")
for name, base in groups.items():
    vals = []
    for f in [f"{base}/log.json"] + sorted(glob.glob(f"{base}_s*/log.json")):
        if not os.path.exists(f): continue
        L = json.load(open(f)); s1 = L["stage1"]; bv = min(s1, key=lambda r: r["val"]["l1"]); s2 = L.get("stage2", [])
        if not s2: continue
        b2 = min(s2, key=lambda r: r["val"]["next_chunk_l1"])
        vals.append([bv["val"]["l1"], bv["held"]["l1"], b2["val"]["next_chunk_l1"], b2["held"]["next_chunk_l1"], b2["val"]["rollout_l1"], b2["held"]["rollout_l1"]])
    v = np.array(vals); m, s = v.mean(0), v.std(0, ddof=1) if len(v) > 1 else np.zeros(6)
    out[name] = dict(n=len(v), mean=m.tolist(), sd=s.tolist(), per_seed=v.tolist())
    print(f"{name:24s} {len(v):5d} | " + " | ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(m, s)))
json.dump(out, open("summary_seeds.json", "w"), indent=1)
