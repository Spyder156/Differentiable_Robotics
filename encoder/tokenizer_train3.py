"""Pipeline 2 v3: image-only tokeniser with chunks cut at the surface's interesting turns, a fair decoder, and the next-move stage.
 A  per-frame input: frozen DINOv2-B [cls ; 4x4 grid] (13056-d), Gaussian-smoothed over time (SIGMA frames) -> Linear 256.
 B  mixing: 3-layer transformer over the whole episode (full attention, smooth sinusoidal time embedding). Output surface h_t.
 C  chunking (CUTS), boundaries fixed before training so no stage can move them to favour itself:
      turns_dino   peaks of the velocity-change profile of the smoothed DINO surface (chunk_turns, PROM, W)
      turns_v1b    the same on the Inertia v1b surface (smoothed sigma 2)
      fixed        every SEG_LEN frames (SEG_LEN = matched to the turn chunker's median length, or 10)
 D  one token per chunk: tok([mean of h ; h_end - h_start ; log length]) -> Z (256). The action head reads ONLY Z and the
    frame's time since the chunk start (frames, sinusoidal; identical information for every chunker), predicts the 7-d action (L1).
 E  next move: a causal transformer over [scene ; Z_1 .. Z_k] predicts Z_{k+1} and its length; the frozen decoder turns the
    predicted token into actions. Loss: L2 on Z + L1 on the decoded actions of the next chunk + log-length. Eval (held-out):
    next-chunk action L1 (teacher forced) and a 30-frame autoregressive rollout L1 from every chunk start.
Train on tasks >= 10 (val = 10% of them); held-out = LIBERO-10 (tasks 0-9), never trained on.
"""
import os, json, glob, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from chunk_turns import chunk_turns
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); FEAT = os.path.join(ROOT, "frozen_feats")
CUTS = os.environ.get("CUTS", "turns_dino"); SEG_LEN = int(os.environ.get("SEG_LEN", "10")); SIGMA = float(os.environ.get("SIGMA", "4"))
PROM = float(os.environ.get("PROM", "0.1")); W = tuple(int(x) for x in os.environ.get("W", "5").split("-")); V1B = os.path.join(ROOT, os.environ.get("TURN_FEATS", "encoder_v1b/features_all"))
STEPS = int(os.environ.get("STEPS", "1500")); STEPS2 = int(os.environ.get("STEPS2", "1500")); BS = int(os.environ.get("BS", "16")); LR = float(os.environ.get("LR", "3e-4")); EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "250"))
STAGE = os.environ.get("STAGE", "12")   # "2": skip stage 1, load the run's model.pt and train only the next-move stage
H_ROLL = int(os.environ.get("H_ROLL", "30")); RUN = os.environ.get("RUN", f"tok4_{CUTS}"); OUT = os.path.join(ROOT, "tokenizer3", RUN); os.makedirs(OUT, exist_ok=True)
SEED = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED); rng = np.random.default_rng(SEED); dev = "cuda"; D = 256   # seed: model init + batch order; the val split is fixed (seed 1)
# ------------------------------------------------------------------ data + fixed chunk boundaries
t0 = time.time(); eps = []
for f in sorted(glob.glob(os.path.join(FEAT, "episode_*.npz"))):
    z = np.load(f); x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], axis=1)
    if SIGMA > 0: x = gaussian_filter1d(x, sigma=SIGMA, axis=0, mode="nearest")
    e = dict(ep=int(z["episode_index"]), task=int(z["task_index"]), x=x.astype(np.float16), act=z["actions"].astype(np.float32), state=z["state"]); T = len(x)
    if CUTS == "turns_dino": e["cuts"] = chunk_turns(x, PROM, 5, W)
    elif CUTS == "turns_v1b":
        zt = np.load(os.path.join(V1B, f"episode_{e['ep']:06d}.npz")); e["cuts"] = chunk_turns(gaussian_filter1d(zt["trained"].astype(np.float32), 2, axis=0, mode="nearest"), PROM, 5, W)
    elif CUTS == "fixed": e["cuts"] = list(range(0, T, SEG_LEN)) + [T] if T % SEG_LEN else list(range(0, T + 1, SEG_LEN))
    else: raise ValueError(CUTS)
    eps.append(e)
pool = [e for e in eps if e["task"] >= 10]; held = [e for e in eps if e["task"] < 10]
_perm = np.random.default_rng(1).permutation(len(pool)); n_val = int(0.1 * len(pool)); val = [pool[i] for i in _perm[:n_val]]; train = [pool[i] for i in _perm[n_val:]]
Xm = np.concatenate([e["x"][::7].astype(np.float32) for e in train]); x_mean, x_std = Xm.mean(0), Xm.std(0) + 1e-3; del Xm
A_all = np.concatenate([e["act"] for e in train]); a_mean, a_std = A_all.mean(0), A_all.std(0) + 1e-6; a_mean[6] = 0; a_std[6] = 1
nch = [len(e["cuts"]) - 1 for e in eps]; lens = np.concatenate([np.diff(e["cuts"]) for e in eps])
print(f"loaded {len(eps)} episodes ({len(train)} train, {len(val)} val, {len(held)} held-out) in {time.time()-t0:.0f}s; CUTS={CUTS} SEG_LEN={SEG_LEN} PROM={PROM} W={W}: chunks/episode median {np.median(nch):.0f}, length p10/med/p90 {np.percentile(lens,10):.0f}/{np.median(lens):.0f}/{np.percentile(lens,90):.0f}", flush=True)
def gripper_events(act): g = np.sign(act[:, 6]); return (np.where(np.diff(g) != 0)[0] + 1).tolist()
# ------------------------------------------------------------------ stage 1 model: surface B + token + fair decoder
def sinus(t, periods):   # t (N,) float frames -> (N, 2*len(periods))
    ang = 2 * math.pi * t[:, None] / torch.tensor(periods, device=t.device)[None]; return torch.cat([torch.sin(ang), torch.cos(ang)], 1)
TAU_P = [4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(13056, D), nn.LayerNorm(D)); self.pos = nn.Linear(10, D)
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.mix = nn.TransformerEncoder(layer, 3)
        self.tok = nn.Sequential(nn.Linear(2 * D + 1, D), nn.GELU(), nn.Linear(D, D))
        self.head = nn.Sequential(nn.Linear(D + 2 * len(TAU_P), 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 7))
    def surface(self, x, mask):
        t = torch.arange(x.shape[1], device=x.device).float(); h = self.inp(x) + self.pos(sinus(t, [32.0, 64.0, 128.0, 256.0, 512.0]))[None]
        return self.mix(h, src_key_padding_mask=~mask)
    def tokens(self, h, cuts):   # h (T,D) one episode -> Z (K,D), raw token features (K, 2D+1)
        feats = torch.stack([torch.cat([h[s:t].mean(0), h[t - 1] - h[s], torch.tensor([math.log(t - s)], device=h.device)]) for s, t in zip(cuts[:-1], cuts[1:])])
        return self.tok(feats), feats
    def actions(self, Z, cuts):   # Z (K,D) -> per-frame actions (T,7): token of the frame's chunk + time since chunk start
        idx = torch.cat([torch.full((t - s,), k, device=Z.device) for k, (s, t) in enumerate(zip(cuts[:-1], cuts[1:]))]); tau = torch.cat([torch.arange(t - s, device=Z.device).float() for s, t in zip(cuts[:-1], cuts[1:])])
        return self.head(torch.cat([Z[idx], sinus(tau, TAU_P)], 1))
model = Model().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
print("stage-1 params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
def batch(elist):
    T = max(len(e["x"]) for e in elist); X = np.zeros((len(elist), T, 13056), np.float32); M = np.zeros((len(elist), T), bool)
    for b, e in enumerate(elist): n = len(e["x"]); X[b, :n] = (e["x"].astype(np.float32) - x_mean) / x_std; M[b, :n] = True
    return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev)
def run_batch(elist):
    X, M = batch(elist); hs = model.surface(X, M); losses, errs = [], []
    for b, e in enumerate(elist):
        Z, _ = model.tokens(hs[b, :len(e["x"])], e["cuts"]); pred = model.actions(Z, e["cuts"]); A = torch.from_numpy((e["act"] - a_mean) / a_std).to(dev)
        err = (pred - A).abs(); losses.append(err.mean()); errs.append(err.mean(1))
    return torch.stack(losses).mean(), errs
def evaluate(elist, tag):
    model.eval(); tot, n, ev_e, ev_n = 0.0, 0, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(elist), 8):
            el = elist[i:i + 8]; _, errs = run_batch(el)
            for e, pf in zip(el, errs):
                pf = pf.cpu().numpy(); T = len(pf); tot += pf.sum(); n += T; m = np.zeros(T, bool)
                for f in gripper_events(e["act"]): m[max(0, f - 4): f + 5] = True
                ev_e += pf[m].sum(); ev_n += m.sum()
    model.train(); r = dict(l1=float(tot / n), l1_near_events=float(ev_e / max(ev_n, 1))); print(f"EVAL1[{tag}] {json.dumps({k: round(v, 4) for k, v in r.items()})}", flush=True); return r
log = dict(cuts=CUTS, seg_len=SEG_LEN, prom=PROM, W=W, seed=SEED, chunks_median=float(np.median(nch)), len_p10=float(np.percentile(lens, 10)), len_median=float(np.median(lens)), len_p90=float(np.percentile(lens, 90)), stage1=[], stage2=[])
best = (9e9, None); t0 = time.time(); run = 0.0
if STAGE == "2":
    log = json.load(open(os.path.join(OUT, "log.json"))); log["stage2"] = []; best = (None, log.get("stage1_best_step")); print("stage 1 skipped: loading model.pt", flush=True)
for step in (range(1, STEPS + 1) if STAGE != "2" else []):
    el = [train[i] for i in rng.choice(len(train), BS, replace=False)]; loss, _ = run_batch(el)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); run += loss.item()
    if step % 50 == 0: print(f"s1 step {step} train L1 {run/50:.4f}  {time.time()-t0:.0f}s", flush=True); run = 0.0
    if step % EVAL_EVERY == 0 or step == STEPS:
        rv = evaluate(val, "val"); rh = evaluate(held, "held-out"); log["stage1"].append(dict(step=step, val=rv, held=rh)); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
        if rv["l1"] < best[0]: best = (rv["l1"], step); torch.save(model.state_dict(), os.path.join(OUT, "model.pt"))
model.load_state_dict(torch.load(os.path.join(OUT, "model.pt"))); model.eval(); log["stage1_best_step"] = best[1]
for p in model.parameters(): p.requires_grad_(False)
print(f"stage 1 done; best val step {best[1]}", flush=True)
# ------------------------------------------------------------------ tokens of every episode from the frozen stage-1 model
with torch.no_grad():
    for i in range(0, len(eps), 8):
        el = eps[i:i + 8]; X, M = batch(el); hs = model.surface(X, M)
        for b, e in enumerate(el): Z, _ = model.tokens(hs[b, :len(e["x"])], e["cuts"]); e["Z"] = Z.cpu(); e["scene"] = hs[b, 0].cpu()
# ------------------------------------------------------------------ stage 2: next move on the manifold
class Policy(nn.Module):
    def __init__(self):
        super().__init__(); self.pos = nn.Embedding(128, D); self.scene = nn.Linear(D, D); self.inp = nn.Linear(D, D)
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.net = nn.TransformerEncoder(layer, 3)
        self.out = nn.Linear(D, D); self.len = nn.Linear(D, 1)
    def forward(self, scene, Z):   # scene (B,D), Z (B,K,D) true tokens (teacher forcing); returns predictions for Z_1..Z_K from prefixes [scene, Z_<k]
        B_, K, _ = Z.shape; x = torch.cat([self.scene(scene)[:, None], self.inp(Z[:, :-1])], 1) + self.pos(torch.arange(K, device=Z.device))[None]
        mask = torch.triu(torch.ones(K, K, device=Z.device, dtype=torch.bool), 1); y = self.net(x, mask=mask); return self.out(y), self.len(y).squeeze(-1)
pol = Policy().to(dev); opt2 = torch.optim.AdamW(pol.parameters(), lr=LR, weight_decay=0.01)
sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS2) / STEPS2)))
def pol_batch(elist):
    K = max(len(e["Z"]) for e in elist); Z = torch.zeros(len(elist), K, D); M = torch.zeros(len(elist), K, dtype=torch.bool); S = torch.stack([e["scene"] for e in elist])
    for b, e in enumerate(elist): Z[b, :len(e["Z"])] = e["Z"]; M[b, :len(e["Z"])] = True
    return S.to(dev), Z.to(dev), M.to(dev)
def pol_loss(elist, with_actions=True):
    S, Z, M = pol_batch(elist); Zp, Lp = pol(S, Z); l_tok = ((Zp - Z) ** 2).sum(-1)[M].mean(); l_act, n_act, l_len = 0.0, 0, 0.0
    for b, e in enumerate(elist):
        cuts = e["cuts"]; K = len(cuts) - 1; L = torch.tensor(np.log(np.diff(cuts)), device=dev, dtype=torch.float32); l_len = l_len + ((Lp[b, :K] - L) ** 2).mean()
        if with_actions:
            pred = model.actions(Zp[b, :K], cuts); A = torch.from_numpy((e["act"] - a_mean) / a_std).to(dev); l_act = l_act + (pred - A).abs().mean(); n_act += 1
    return l_tok, l_len / len(elist), (l_act / max(n_act, 1))
@torch.no_grad()
def pol_eval(elist, tag):
    pol.eval(); nxt, n, roll, nr = 0.0, 0, 0.0, 0
    for i in range(0, len(elist), 8):
        el = elist[i:i + 8]; S, Z, M = pol_batch(el); Zp, Lp = pol(S, Z)
        for b, e in enumerate(el):
            cuts = e["cuts"]; K = len(cuts) - 1; A = (e["act"] - a_mean) / a_std; T = len(A)
            pred = model.actions(Zp[b, :K], cuts).cpu().numpy(); err = np.abs(pred - A).mean(1)
            nxt += err[cuts[1]:].sum(); n += T - cuts[1]      # next-chunk error, teacher forced, excluding the first chunk (no past move to condition on)
            for k in range(1, K):   # autoregressive rollout of H_ROLL frames from the start of chunk k, given true tokens < k
                s = cuts[k]
                if s + H_ROLL > T: break
                ctx = Z[b:b + 1, :k].clone(); out = []; t = s
                while t < s + H_ROLL:
                    zp, lp = pol(S[b:b + 1], torch.cat([ctx, torch.zeros(1, 1, D, device=dev)], 1)); z1 = zp[0, ctx.shape[1]]; n1 = int(np.clip(round(math.exp(lp[0, ctx.shape[1]].item())), 1, 64))
                    out.append(model.actions(z1[None], [0, n1]).cpu().numpy()); ctx = torch.cat([ctx, z1[None, None]], 1); t += n1
                P = np.concatenate(out)[:H_ROLL]; roll += np.abs(P - A[s:s + H_ROLL]).mean(); nr += 1
    pol.train(); r = dict(next_chunk_l1=float(nxt / max(n, 1)), rollout_l1=float(roll / max(nr, 1)), n_rollouts=nr); print(f"EVAL2[{tag}] {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})}", flush=True); return r
t0 = time.time(); run = np.zeros(3)
for step in range(1, STEPS2 + 1):
    el = [train[i] for i in rng.choice(len(train), BS, replace=False)]; l_tok, l_len, l_act = pol_loss(el); loss = l_tok + l_len + l_act
    opt2.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt2.step(); sched2.step(); run += [l_tok.item(), l_len.item(), float(l_act)]
    if step % 50 == 0: print(f"s2 step {step} tok {run[0]/50:.3f} len {run[1]/50:.3f} act {run[2]/50:.4f}  {time.time()-t0:.0f}s", flush=True); run[:] = 0
    if step % EVAL_EVERY == 0 or step == STEPS2:
        rv = pol_eval(val, "val"); rh = pol_eval(held, "held-out"); log["stage2"].append(dict(step=step, val=rv, held=rh)); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
torch.save(pol.state_dict(), os.path.join(OUT, "policy.pt")); print("DONE tokenizer3", flush=True)
