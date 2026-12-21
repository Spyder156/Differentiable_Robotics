"""Mean ± sd over seeds for the v4 runs (tok5_<name>_s<seed>)."""
import json, glob, os, numpy as np
groups = {"turns 0.10": "tok5_turns_p01", "fixed 25": "tok5_fixed25", "turns 0.15": "tok5_turns_p015", "fixed 37": "tok5_fixed37", "fixed 10": "tok5_fixed10"}
out = {}; print(f"{'chunker':12s} seeds chunks | s1 val | s1 held | next val | next held | roll val | roll held")
for name, base in groups.items():
    vals = []; ch = None
    for f in sorted(glob.glob(f"{base}_s*/log.json")):
        import re
        if not re.search(r"_s\d+/log\.json$", f): continue
        L = json.load(open(f)); s1 = L["stage1"]; s2 = L.get("stage2", []); ch = L["chunks_median"]
        if not s1 or not s2: continue
        bv = min(s1, key=lambda r: r["val"]["l1"]); b2 = min(s2, key=lambda r: r["val"]["next_chunk_l1"])
        vals.append([bv["val"]["l1"], bv["held"]["l1"], b2["val"]["next_chunk_l1"], b2["held"]["next_chunk_l1"], b2["val"]["rollout_l1"], b2["held"]["rollout_l1"]])
    if not vals: continue
    v = np.array(vals); m = v.mean(0); s = v.std(0, ddof=1) if len(v) > 1 else np.zeros(6); out[name] = dict(n=len(v), chunks=ch, mean=m.tolist(), sd=s.tolist(), per_seed=v.tolist())
    print(f"{name:12s} {len(v):5d} {ch:6.0f} | " + " | ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(m, s)))
json.dump(out, open("summary_seeds.json", "w"), indent=1)
