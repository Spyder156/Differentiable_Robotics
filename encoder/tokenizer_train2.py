"""Pipeline 2, full idea, image-only, on smoothed frozen DINO.
 A  per-frame input: frozen DINOv2-B [cls ; 4x4 patch grid] (13056-d), Gaussian-smoothed (sigma frames) along time in the
    full feature space, offline and bidirectional. A linear layer maps it to d=256.
 B  learned mixing: a transformer encoder over the whole episode, full attention. Output surface h_t.
 C  chunking of the surface. MODE:
      learned  penalised straight-piece fit on h (parameter-free, count emerges; breakpoints are stop-gradient, the
               gradient reaches B through the token contents)
      fixed    every SEG_LEN frames
      gripper  cut at gripper command flips (the obvious cheap alternative)
 D  one token per chunk: [mean of h over the chunk ; h_end - h_start ; log length] -> linear. The action head reads ONLY
    the chunk token and the frame's position inside the chunk, never h_t, and predicts the frame's 7-d action (L1).
Train on tasks >= 10 (Spatial/Object/Goal); evaluate on LIBERO-10 (tasks 0-9), which is never trained on.
"""
import os, json, glob, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); FEAT = os.path.join(ROOT, "frozen_feats")
MODE = os.environ.get("MODE", "learned"); SEG_LEN = int(os.environ.get("SEG_LEN", "10")); RHO = float(os.environ.get("RHO", "1.0")); SIGMA = float(os.environ.get("SIGMA", "4"))
STEPS = int(os.environ.get("STEPS", "3000")); BS = int(os.environ.get("BS", "16")); LR = float(os.environ.get("LR", "3e-4")); EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "500"))
POS = os.environ.get("POS", "smooth")   # smooth: low-frequency sinusoids of absolute time (keeps the surface smooth); learned: per-frame embedding (jitters)
RUN = os.environ.get("RUN", f"tok2_{MODE}"); OUT = os.path.join(ROOT, "tokenizer2", RUN); os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); rng = np.random.default_rng(0); dev = "cuda"; D = 256
# ------------------------------------------------------------------ data
t0 = time.time(); eps = []
for f in sorted(glob.glob(os.path.join(FEAT, "episode_*.npz"))):
    z = np.load(f); x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], axis=1)
    if SIGMA > 0: x = gaussian_filter1d(x, sigma=SIGMA, axis=0, mode="nearest")
    eps.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), x=x.astype(np.float16), act=z["actions"].astype(np.float32), state=z["state"]))
pool = [e for e in eps if e["task"] >= 10]; held = [e for e in eps if e["task"] < 10]
_perm = np.random.default_rng(1).permutation(len(pool)); n_val = int(0.1 * len(pool))
val = [pool[i] for i in _perm[:n_val]]; train = [pool[i] for i in _perm[n_val:]]     # in-distribution validation: 10% of the training suites' episodes
Xm = np.concatenate([e["x"][::7].astype(np.float32) for e in train]); x_mean, x_std = Xm.mean(0), Xm.std(0) + 1e-3; del Xm
A_all = np.concatenate([e["act"] for e in train]); a_mean, a_std = A_all.mean(0), A_all.std(0) + 1e-6; a_mean[6] = 0; a_std[6] = 1   # gripper stays +-1
print(f"loaded {len(eps)} episodes ({len(train)} train, {len(val)} val, {len(held)} held-out) in {time.time()-t0:.0f}s; MODE={MODE} SEG_LEN={SEG_LEN} RHO={RHO} SIGMA={SIGMA}", flush=True)
def gripper_cuts(act):
    g = np.sign(act[:, 6]); return [0] + (np.where(np.diff(g) != 0)[0] + 1).tolist() + [len(act)]
# ------------------------------------------------------------------ chunker (parameter-free straight-piece fit)
def seg_costs(h):
    T = len(h); C = np.full((T, T), np.inf, np.float32)
    for i in range(T - 1):
        u = h[i:] - h[i]; n = len(u); k = np.arange(n, dtype=np.float32)
        uu = np.einsum("td,td->t", u, u); cum_uu = np.cumsum(uu); cum_ku = np.cumsum(k[:, None] * u, axis=0); cum_kk = np.cumsum(k * k)
        j = np.arange(1, n); alpha = 1.0 / j; cross = np.einsum("td,td->t", cum_ku[j], u[j])
        C[i, i + j] = np.maximum(cum_uu[j] - 2 * alpha * cross + alpha ** 2 * cum_kk[j] * uu[j], 0)
    return C
def pl_fit(h, lam):
    T = len(h); C = seg_costs(h); best = np.full(T, np.inf); prev = np.full(T, -1); best[0] = 0.0
    for j in range(1, T):
        cand = best[:j] + C[:j, j] + lam; i = int(np.argmin(cand)); best[j] = cand[i]; prev[j] = i
    bp = [T - 1]
    while bp[-1] > 0: bp.append(int(prev[bp[-1]]))
    return bp[::-1]
def boundaries(h_np, e):
    """returns list of cut positions [0, c1, ..., T] (segment k = frames c_k .. c_{k+1}-1)."""
    T = len(h_np)
    if MODE == "fixed": return list(range(0, T, SEG_LEN)) + [T] if T % SEG_LEN else list(range(0, T + 1, SEG_LEN))
    if MODE == "gripper": return gripper_cuts(e["act"])
    sig2 = float(np.median((np.diff(h_np, axis=0) ** 2).sum(1))) + 1e-9      # one step length squared on the learned surface
    bp = pl_fit(h_np, RHO * sig2 * 20.0); return bp[:-1] + [T]
# ------------------------------------------------------------------ model
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(13056, D), nn.LayerNorm(D))
        self.pos = nn.Embedding(640, D) if POS == "learned" else nn.Linear(10, D)
        self.periods = torch.tensor([32.0, 64.0, 128.0, 256.0, 512.0])   # frames; smooth in t, episode-length independent
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, 3)
        self.tok = nn.Sequential(nn.Linear(2 * D + 1, D), nn.GELU(), nn.Linear(D, D))
        self.head = nn.Sequential(nn.Linear(D + 16, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 7))
    def surface(self, x, mask):                      # x (B,T,13056) float, mask (B,T) True = valid
        t = torch.arange(x.shape[1], device=x.device).float()
        if POS == "learned": pe = self.pos(t.long())
        else: ang = 2 * math.pi * t[:, None] / self.periods.to(x.device)[None]; pe = self.pos(torch.cat([torch.sin(ang), torch.cos(ang)], 1))
        h = self.inp(x) + pe[None]
        return self.mix(h, src_key_padding_mask=~mask)
    def decode(self, h, cuts_list):
        """h (B,T,D); cuts_list: per episode list of cut positions. returns per-frame action predictions (B,T,7)."""
        B_, T, _ = h.shape; out = torch.zeros(B_, T, 7, device=h.device)
        for b, cuts in enumerate(cuts_list):
            toks, idx, tau = [], [], []
            for k in range(len(cuts) - 1):
                s, t = cuts[k], cuts[k + 1]
                if t <= s: continue
                seg = h[b, s:t]; z = torch.cat([seg.mean(0), seg[-1] - seg[0], torch.tensor([math.log(t - s)], device=h.device)])
                toks.append(z); idx += [len(toks) - 1] * (t - s); tau += [(i + 0.5) / (t - s) for i in range(t - s)]
            Z = self.tok(torch.stack(toks)); idx = torch.tensor(idx, device=h.device); tau = torch.tensor(tau, device=h.device)
            freqs = torch.arange(1, 9, device=h.device).float() * math.pi; phi = torch.cat([torch.sin(tau[:, None] * freqs), torch.cos(tau[:, None] * freqs)], 1)
            out[b, :len(idx)] = self.head(torch.cat([Z[idx], phi], 1))
        return out
model = Model().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
print("params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
def batch(elist):
    T = max(len(e["x"]) for e in elist); X = np.zeros((len(elist), T, 13056), np.float32); A = np.zeros((len(elist), T, 7), np.float32); M = np.zeros((len(elist), T), bool)
    for b, e in enumerate(elist):
        n = len(e["x"]); X[b, :n] = (e["x"].astype(np.float32) - x_mean) / x_std; A[b, :n] = (e["act"] - a_mean) / a_std; M[b, :n] = True
    return torch.from_numpy(X).to(dev), torch.from_numpy(A).to(dev), torch.from_numpy(M).to(dev)
def run_batch(elist, train_mode):
    X, A, M = batch(elist); h = model.surface(X, M)
    cuts = [boundaries(h[b, :len(e["x"])].detach().float().cpu().numpy(), e) for b, e in enumerate(elist)]
    pred = model.decode(h, cuts); err = (pred - A).abs() * M[..., None]
    return err.sum() / (M.sum() * 7), cuts, err, M
# ------------------------------------------------------------------ eval
def evaluate(elist, tag):
    model.eval(); tot, n, ev_err, ev_n, oth_err, oth_n = 0.0, 0, 0.0, 0, 0.0, 0; nseg, bps, sbend = [], {}, []
    with torch.no_grad():
        for i in range(0, len(elist), 8):
            el = elist[i:i + 8]; X, A, M = batch(el); hs = model.surface(X, M); loss, cuts, err, M = run_batch(el, False)
            for b, e in enumerate(el):
                T = len(e["x"]); pf = err[b, :T].mean(1).cpu().numpy(); tot += pf.sum(); n += T
                hb = hs[b, :T].float().cpu().numpy(); dl = np.diff(hb, axis=0); aa, bb = dl[:-1], dl[1:]
                sbend.append(np.median(np.degrees(np.arccos(np.clip(np.einsum("td,td->t", aa, bb) / (np.linalg.norm(aa, axis=1) * np.linalg.norm(bb, axis=1) + 1e-9), -1, 1)))))
                evf = [t for t in gripper_cuts(e["act"])[1:-1]]; m = np.zeros(T, bool)
                for f in evf: m[max(0, f - 4): f + 5] = True
                ev_err += pf[m].sum(); ev_n += m.sum(); oth_err += pf[~m].sum(); oth_n += (~m).sum()
                nseg.append(len(cuts[b]) - 1); bps.setdefault(e["task"], []).append((T, cuts[b][1:-1], evf))
    rep, hit, hitr = [], [], []
    for task, lst in bps.items():
        pos = [c / (T - 1) for T, cuts, _ in lst for c in cuts]
        if len(pos) >= 20:
            hist = np.histogram(pos, bins=40, range=(0, 1))[0]; null = np.array([np.histogram(rng.uniform(0, 1, len(pos)), bins=40, range=(0, 1))[0].max() for _ in range(200)]); rep.append(hist.max() / np.percentile(null, 95))
        for T, cuts, evf in lst:
            if evf and cuts:
                hit.append(np.mean([min(abs(c - f) for c in cuts) <= 4 for f in evf])); hitr.append(np.mean([np.mean([min(abs(c - f) for c in rng.choice(np.arange(1, T - 1), len(cuts), replace=False)) <= 4 for f in evf]) for _ in range(10)]))
    r = dict(surface_bend=float(np.median(sbend)), l1=float(tot / n), l1_near_events=float(ev_err / max(ev_n, 1)), l1_elsewhere=float(oth_err / max(oth_n, 1)), segments_median=float(np.median(nseg)), seg_len_median=float(np.median([T for T, _, _ in sum(bps.values(), [])]) / np.median(nseg)),
             repeat_per_task=float(np.mean(rep)) if rep else None, event_hit=float(np.mean(hit)) if hit else None, event_hit_random=float(np.mean(hitr)) if hitr else None)
    model.train(); print(f"EVAL[{tag}] " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); return r
# ------------------------------------------------------------------ train
log = []; t0 = time.time(); run = 0.0
for step in range(1, STEPS + 1):
    el = [train[i] for i in rng.choice(len(train), BS, replace=False)]
    loss, cuts, _, _ = run_batch(el, True)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); run += loss.item()
    if step % 50 == 0: print(f"step {step} train L1 {run/50:.4f}  segs/ep {np.mean([len(c)-1 for c in cuts]):.1f}  {time.time()-t0:.0f}s", flush=True); run = 0.0
    if step % EVAL_EVERY == 0 or step == STEPS:
        rv = evaluate(val, "val"); r = evaluate(held, "held-out"); r["step"] = step; r["val"] = rv; log.append(r); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
        torch.save(model.state_dict(), os.path.join(OUT, "model.pt"))
# ---- save held-out surfaces and cuts of task 0 for figures
model.eval(); dump = []
with torch.no_grad():
    for e in [e for e in held if e["task"] == 0][:12]:
        X, A, M = batch([e]); h = model.surface(X, M)[0].float().cpu().numpy(); dump.append(dict(ep=e["ep"], h=h.astype(np.float16), cuts=boundaries(h, e), events=gripper_cuts(e["act"])[1:-1]))
np.save(os.path.join(OUT, "task0_surfaces.npy"), np.array(dump, dtype=object), allow_pickle=True)
print("DONE tokenizer", flush=True)
