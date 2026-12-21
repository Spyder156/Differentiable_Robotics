"""Does mixing (stage B) sharpen the motion boundaries? For a trained tokenizer_train3 run: chunk the ENRICHED surface
h (B's output, held-out LIBERO-10) with the same turn chunker and compare with the input-surface cuts: chunks/episode,
gripper-flip hit, eef-stop hit, and agreement between the two cut sets (fraction of input cuts within 4 frames of a B cut).
env: RUN."""
import os, json, glob, math, numpy as np, torch
from scipy.ndimage import gaussian_filter1d
from chunk_turns import chunk_turns
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ.get("RUN", "tok4_turns_dino"); dev = "cuda"; rng = np.random.default_rng(0)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer_viz3.py")).read().split("def ubox")[0].replace('NDEMO = int(os.environ.get("NDEMO", "2"))', 'NDEMO = 0'))   # model + normalisation, no recordings
def events(a): g = np.sign(a[:, 6]); return (np.where(np.diff(g) != 0)[0] + 1).tolist()
def eef_stops(st):
    sp = gaussian_filter1d(np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1), 1.5); thr = np.percentile(sp, 30); return [t for t in range(3, len(sp) - 3) if sp[t] < thr and sp[t] == sp[t - 3:t + 4].min()]
def hits(inner, ev, T):
    if not inner or not ev: return None, None
    rnd = [rng.choice(np.arange(1, T - 1), len(inner), replace=False) for _ in range(10)]
    return np.mean([min(abs(x - f) for x in inner) <= 4 for f in ev]), np.mean([np.mean([min(abs(x - f) for x in r) <= 4 for f in ev]) for r in rnd])
held = [e for e in eps if e["task"] < 10]; res = {}
for sname in ["input", "B_raw", "B_s2"]: res[sname] = dict(n=[], gh=[], ghr=[], sh=[], shr=[], agree=[])
for e in held:
    x, act, state = load_x(e); T = len(x); ev = events(act); st = eef_stops(state)
    with torch.no_grad(): h = model.surface(torch.from_numpy((x - x_mean) / x_std).float()[None].to(dev), torch.ones(1, T, dtype=torch.bool, device=dev))[0].cpu().numpy()
    cuts = {"input": chunk_turns(x, PROM, 5, W), "B_raw": chunk_turns(h, PROM, 5, W), "B_s2": chunk_turns(gaussian_filter1d(h, 2, axis=0, mode="nearest"), PROM, 5, W)}
    for sname, c in cuts.items():
        inner = c[1:-1]; r = res[sname]; r["n"].append(len(c) - 1); a, b = hits(inner, ev, T); s_, t_ = hits(inner, st, T)
        if a is not None: r["gh"].append(a); r["ghr"].append(b)
        if s_ is not None: r["sh"].append(s_); r["shr"].append(t_)
        if sname != "input" and inner and cuts["input"][1:-1]: r["agree"].append(np.mean([min(abs(x_ - y) for y in inner) <= 4 for x_ in cuts["input"][1:-1]]))
out = {}
for sname, r in res.items():
    out[sname] = dict(chunks_median=float(np.median(r["n"])), gripper_hit=float(np.mean(r["gh"])), gripper_hit_random=float(np.mean(r["ghr"])), stop_hit=float(np.mean(r["sh"])), stop_hit_random=float(np.mean(r["shr"])), input_cuts_matched=float(np.mean(r["agree"])) if r["agree"] else None)
    print(sname, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[sname].items()}), flush=True)
json.dump(out, open(os.path.join(ROOT, "tokenizer3", RUN, "chunk_on_B.json"), "w"), indent=1); print("DONE chunk_on_B", flush=True)
