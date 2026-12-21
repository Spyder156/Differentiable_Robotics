"""Pipeline 2 v4: destination decoder on the manifold (ACT's time-slot queries replaced by points on the surface).
 A  frozen DINOv2-B [cls ; 4x4 grid] (13056-d), Gaussian-smoothed over time (SIGMA frames) -> Linear 256.
 B  CAUSAL transformer over the episode (attention to the past only, so h_t exists at run time) -> h_t, LayerNormed.
 C  chunk boundaries from the input surface, fixed before training (CUTS = turns_dino | fixed). A chunk k = frames s_k .. e_k-1.
 D  token = the move on the manifold: Delta_k = h_{e_k-1} - h_{s_k} (direction + length). Decoder, per frame of the chunk:
      q_t = W_q [ h_t ; h_end - h_t ]                 where I am, what remains
      memory_k = { W_m Delta_k , W_s h_start }         the move and its start
      a_t = W_a TransformerDecoder(q_s..q_t | memory_k, causal self-attention over the chunk's frames so far)
    No clock, no length: every frame asks the same question; the chunk ends when h_t reaches h_end. L1 on the 7-d action.
 E  next move: a causal transformer over [scene ; (h_start, Delta)_1..k] predicts Delta_{k+1}; the frozen decoder turns it into
    actions with the true h_t (observation teacher forcing) and destination h_start + Delta_hat. Loss: L2 on Delta + L1 on actions.
    Eval: next-chunk action L1 (true past tokens) and a 30-frame rollout from every chunk start with predicted tokens fed back
    (token-autoregressive; observations and switch times from the demo).
Train = tasks >= 10 (val = 10% of them, in-distribution); held-out = LIBERO-10 (tasks 0-9), never trained on.
"""
import os, json, glob, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from chunk_turns import chunk_turns
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); FEAT = os.path.join(ROOT, "frozen_feats")
CUTS = os.environ.get("CUTS", "turns_dino"); SEG_LEN = int(os.environ.get("SEG_LEN", "10")); SIGMA = float(os.environ.get("SIGMA", "4"))
PROM = float(os.environ.get("PROM", "0.1")); W = tuple(int(x) for x in os.environ.get("W", "5").split("-"))
STEPS = int(os.environ.get("STEPS", "1500")); STEPS2 = int(os.environ.get("STEPS2", "1500")); BS = int(os.environ.get("BS", "16")); LR = float(os.environ.get("LR", "3e-4")); EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "250"))
H_ROLL = int(os.environ.get("H_ROLL", "30")); STAGE = os.environ.get("STAGE", "12"); DEC_LAYERS = int(os.environ.get("DEC_LAYERS", "2"))
EVAL_EVERY2 = int(os.environ.get("EVAL_EVERY2", "500")); ROLL_SUB = int(os.environ.get("ROLL_SUB", "3"))   # stage-2 eval cadence; rollouts on every ROLL_SUB-th held-out episode
FT2 = int(os.environ.get("FT2", "0"))            # 1: in stage 2 also fine-tune the decoder on the policy's predicted destinations (reconstruction term kept)
DEST_NOISE = float(os.environ.get("DEST_NOISE", "0"))   # stage-1 augmentation: jitter the destination by DEST_NOISE * |Delta| (per chunk) so the decoder tolerates imperfect predicted destinations
SEED = int(os.environ.get("SEED", "0")); RUN = os.environ.get("RUN", f"tok5_{CUTS}"); OUT = os.path.join(ROOT, "tokenizer4", RUN); os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED); rng = np.random.default_rng(SEED); dev = "cuda" if torch.cuda.is_available() else "cpu"; D = 256
# ------------------------------------------------------------------ data + fixed chunk boundaries
def load_data():
    t0 = time.time(); eps = []
    for f in sorted(glob.glob(os.path.join(FEAT, "episode_*.npz"))):
        z = np.load(f); x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], axis=1)
        if SIGMA > 0: x = gaussian_filter1d(x, sigma=SIGMA, axis=0, mode="nearest")
        e = dict(ep=int(z["episode_index"]), task=int(z["task_index"]), x=x.astype(np.float16), act=z["actions"].astype(np.float32), state=z["state"]); T = len(x)
        if CUTS == "turns_dino": e["cuts"] = chunk_turns(x, PROM, 5, W)
        elif CUTS == "fixed": e["cuts"] = list(range(0, T, SEG_LEN)) + [T] if T % SEG_LEN else list(range(0, T + 1, SEG_LEN))
        else: raise ValueError(CUTS)
        eps.append(e)
    print(f"loaded {len(eps)} episodes in {time.time()-t0:.0f}s", flush=True); return eps
# ------------------------------------------------------------------ models
class Surface(nn.Module):   # A -> B (causal)
    def __init__(self):
        super().__init__(); self.inp = nn.Sequential(nn.Linear(13056, D), nn.LayerNorm(D)); self.pos = nn.Linear(10, D)
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.mix = nn.TransformerEncoder(layer, 3); self.out = nn.LayerNorm(D)
    def forward(self, x, mask):   # x (B,T,13056), mask (B,T) True = valid -> h (B,T,D); frame t sees frames <= t only
        T = x.shape[1]; t = torch.arange(T, device=x.device).float(); ang = 2 * math.pi * t[:, None] / torch.tensor([32.0, 64.0, 128.0, 256.0, 512.0], device=x.device)[None]
        h = self.inp(x) + self.pos(torch.cat([torch.sin(ang), torch.cos(ang)], 1))[None]; causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        return self.out(self.mix(h, mask=causal, src_key_padding_mask=~mask))
class Decoder(nn.Module):   # D: destination decoder
    def __init__(self):
        super().__init__(); self.q = nn.Linear(2 * D, D); self.m = nn.Linear(D, D); self.s = nn.Linear(D, D)
        layer = nn.TransformerDecoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.dec = nn.TransformerDecoder(layer, DEC_LAYERS); self.a = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 7))
    def forward(self, hq, hend, hstart, delta, pad):
        """hq (N,L,D) frames of N chunks (padded); hend/hstart/delta (N,D); pad (N,L) True = padding. returns actions (N,L,7)."""
        q = self.q(torch.cat([hq, hend[:, None] - hq], -1)); mem = torch.stack([self.m(delta), self.s(hstart)], 1); L = hq.shape[1]
        causal = torch.triu(torch.ones(L, L, device=hq.device, dtype=torch.bool), 1)
        return self.a(self.dec(q, mem, tgt_mask=causal, tgt_key_padding_mask=pad))
def pack_chunks(hs, elist, dests=None):
    """Gather every chunk of every episode into one padded batch. hs: list of (T,D) surfaces. dests: optional list of (K,D) destinations
    to use instead of the true chunk ends (stage 2). returns hq, hend, hstart, delta, pad, and (b, s, e) index list."""
    idx = [(b, s, e) for b, e_ in enumerate(elist) for s, e in zip(e_["cuts"][:-1], e_["cuts"][1:])]; L = max(e - s for _, s, e in idx); N = len(idx)
    hq = hs[0].new_zeros(N, L, D); pad = torch.ones(N, L, dtype=torch.bool, device=hs[0].device); hstart = hs[0].new_zeros(N, D); hend = hs[0].new_zeros(N, D)
    for n, (b, s, e) in enumerate(idx):
        hq[n, :e - s] = hs[b][s:e]; pad[n, :e - s] = False; hstart[n] = hs[b][s]; hend[n] = hs[b][e - 1]
    if dests is not None:
        k = 0
        for b, e_ in enumerate(elist):
            K = len(e_["cuts"]) - 1; hend[k:k + K] = dests[b]; k += K
    return hq, hend, hstart, hend - hstart, pad, idx
class Policy(nn.Module):   # E: next move on the manifold
    def __init__(self):
        super().__init__(); self.pos = nn.Embedding(128, D); self.scene = nn.Linear(D, D); self.inp = nn.Linear(2 * D, D)
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.net = nn.TransformerEncoder(layer, 3); self.out = nn.Linear(D, D)
    def forward(self, scene, U):   # scene (B,D); U (B,K,2D) = [h_start ; Delta] of chunks 1..K. prediction at position k-1 (k=1..K) = Delta_k from [scene, U_<k]
        B_, K, _ = U.shape; x = torch.cat([self.scene(scene)[:, None], self.inp(U[:, :-1])], 1) + self.pos(torch.arange(K, device=U.device))[None]
        mask = torch.triu(torch.ones(K, K, device=U.device, dtype=torch.bool), 1); return self.out(self.net(x, mask=mask))
# ------------------------------------------------------------------ run
if __name__ == "__main__":
    eps = load_data(); pool = [e for e in eps if e["task"] >= 10]; held = [e for e in eps if e["task"] < 10]
    _perm = np.random.default_rng(1).permutation(len(pool)); n_val = int(0.1 * len(pool)); val = [pool[i] for i in _perm[:n_val]]; train = [pool[i] for i in _perm[n_val:]]
    Xm = np.concatenate([e["x"][::7].astype(np.float32) for e in train]); x_mean, x_std = Xm.mean(0), Xm.std(0) + 1e-3; del Xm
    A_all = np.concatenate([e["act"] for e in train]); a_mean, a_std = A_all.mean(0), A_all.std(0) + 1e-6; a_mean[6] = 0; a_std[6] = 1
    np.savez(os.path.join(OUT, "norm.npz"), x_mean=x_mean, x_std=x_std, a_mean=a_mean, a_std=a_std)
    nch = [len(e["cuts"]) - 1 for e in eps]; lens = np.concatenate([np.diff(e["cuts"]) for e in eps])
    print(f"{len(train)} train, {len(val)} val, {len(held)} held-out; CUTS={CUTS} SEG_LEN={SEG_LEN} PROM={PROM} W={W} seed {SEED}: chunks/episode median {np.median(nch):.0f}, length p10/med/p90 {np.percentile(lens,10):.0f}/{np.median(lens):.0f}/{np.percentile(lens,90):.0f}", flush=True)
    def gripper_events(act): g = np.sign(act[:, 6]); return (np.where(np.diff(g) != 0)[0] + 1).tolist()
    surf, dec = Surface().to(dev), Decoder().to(dev); params = list(surf.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    print("stage-1 params %.1fM" % (sum(p.numel() for p in params) / 1e6), flush=True)
    def batch(elist):
        T = max(len(e["x"]) for e in elist); X = np.zeros((len(elist), T, 13056), np.float32); M = np.zeros((len(elist), T), bool)
        for b, e in enumerate(elist): n = len(e["x"]); X[b, :n] = (e["x"].astype(np.float32) - x_mean) / x_std; M[b, :n] = True
        return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev)
    def decode_all(hs, elist, dests=None):
        """per-frame action predictions for every episode: list of (T,7)"""
        hq, hend, hstart, delta, pad, idx = pack_chunks(hs, elist, dests); A = dec(hq, hend, hstart, delta, pad); out = [hs[b].new_zeros(len(e["x"]), 7) for b, e in enumerate(elist)]
        for n, (b, s, e) in enumerate(idx): out[b][s:e] = A[n, :e - s]
        return out
    def run_batch(elist, noise=0.0):
        X, M = batch(elist); H = surf(X, M); hs = [H[b, :len(e["x"])] for b, e in enumerate(elist)]; dests = None
        if noise > 0:   # jittered destinations (training only): h_end + noise * |Delta| * unit Gaussian direction
            dests = []
            for b, e in enumerate(elist):
                c = e["cuts"]; he_ = torch.stack([hs[b][t - 1] for t in c[1:]]); hs_ = torch.stack([hs[b][t] for t in c[:-1]]); g = torch.randn_like(he_); g = g / (g.norm(dim=1, keepdim=True) + 1e-9)
                dests.append(he_ + noise * (he_ - hs_).norm(dim=1, keepdim=True) * g)
        preds = decode_all(hs, elist, dests); losses, errs = [], []
        for e, p in zip(elist, preds): err = (p - torch.from_numpy((e["act"] - a_mean) / a_std).to(dev)).abs(); losses.append(err.mean()); errs.append(err.mean(1))
        return torch.stack(losses).mean(), errs
    def evaluate(elist, tag):
        surf.eval(); dec.eval(); tot, n, ev_e, ev_n = 0.0, 0, 0.0, 0
        with torch.no_grad():
            for i in range(0, len(elist), 8):
                el = elist[i:i + 8]; _, errs = run_batch(el)
                for e, pf in zip(el, errs):
                    pf = pf.cpu().numpy(); T = len(pf); tot += pf.sum(); n += T; m = np.zeros(T, bool)
                    for f in gripper_events(e["act"]): m[max(0, f - 4): f + 5] = True
                    ev_e += pf[m].sum(); ev_n += m.sum()
        surf.train(); dec.train(); r = dict(l1=float(tot / n), l1_near_events=float(ev_e / max(ev_n, 1))); print(f"EVAL1[{tag}] {json.dumps({k: round(v, 4) for k, v in r.items()})}", flush=True); return r
    log = dict(cuts=CUTS, seg_len=SEG_LEN, prom=PROM, W=W, seed=SEED, dec_layers=DEC_LAYERS, chunks_median=float(np.median(nch)), len_p10=float(np.percentile(lens, 10)), len_median=float(np.median(lens)), len_p90=float(np.percentile(lens, 90)), stage1=[], stage2=[])
    best = (9e9, None); t0 = time.time(); run = 0.0
    BASE = os.path.join(ROOT, "tokenizer4", os.environ.get("BASE", RUN))   # stage-2-only runs may start from another run's stage 1
    if STAGE == "2":
        log = json.load(open(os.path.join(BASE, "log.json"))); log["stage2"] = []; log["base"] = os.path.basename(BASE); print("stage 1 skipped: loading", os.path.join(BASE, "model.pt"), flush=True)
        if BASE != OUT: import shutil; shutil.copy(os.path.join(BASE, "model.pt"), os.path.join(OUT, "model.pt"))
    for step in (range(1, STEPS + 1) if STAGE != "2" else []):
        el = [train[i] for i in rng.choice(len(train), BS, replace=False)]; loss, _ = run_batch(el, DEST_NOISE)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); run += loss.item()
        if step % 50 == 0: print(f"s1 step {step} train L1 {run/50:.4f}  {time.time()-t0:.0f}s", flush=True); run = 0.0
        if step % EVAL_EVERY == 0 or step == STEPS:
            rv = evaluate(val, "val"); rh = evaluate(held, "held-out"); log["stage1"].append(dict(step=step, val=rv, held=rh)); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
            if rv["l1"] < best[0]: best = (rv["l1"], step); log["stage1_best_step"] = step; torch.save(dict(surf=surf.state_dict(), dec=dec.state_dict()), os.path.join(OUT, "model.pt"))
    ck = torch.load(os.path.join(OUT, "model.pt")); surf.load_state_dict(ck["surf"]); dec.load_state_dict(ck["dec"]); surf.eval(); dec.eval()
    for p in params: p.requires_grad_(False)
    print(f"stage 1 done; best val step {log.get('stage1_best_step')}", flush=True)
    # ---- surfaces of every episode from the frozen stage 1 (B is causal, so these are run-time embeddings)
    with torch.no_grad():
        for i in range(0, len(eps), 8):
            el = eps[i:i + 8]; X, M = batch(el); H = surf(X, M)
            for b, e in enumerate(el): e["h"] = H[b, :len(e["x"])].cpu()
    # ------------------------------------------------------------------ stage 2
    pol = Policy().to(dev); groups2 = [dict(params=list(pol.parameters()), lr=LR)]
    if FT2:
        for p in dec.parameters(): p.requires_grad_(True)
        groups2.append(dict(params=list(dec.parameters()), lr=0.3 * LR))
    opt2 = torch.optim.AdamW(groups2, weight_decay=0.01)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS2) / STEPS2)))
    def tokens_of(e, h=None):   # (K, 2D) = [h_start ; Delta] per chunk, and (K,D) true destinations
        h = e["h"] if h is None else h; c = e["cuts"]; hs_ = torch.stack([h[s] for s in c[:-1]]); he_ = torch.stack([h[t - 1] for t in c[1:]]); return torch.cat([hs_, he_ - hs_], 1), he_
    def pol_batch(elist):
        K = max(len(e["cuts"]) - 1 for e in elist); U = torch.zeros(len(elist), K, 2 * D); M = torch.zeros(len(elist), K, dtype=torch.bool); S = torch.stack([e["h"][0] for e in elist]); DT = torch.zeros(len(elist), K, D)
        for b, e in enumerate(elist): u, he_ = tokens_of(e); U[b, :len(u)] = u; M[b, :len(u)] = True; DT[b, :len(u)] = he_ - u[:, :D]
        return S.to(dev), U.to(dev), M.to(dev), DT.to(dev)
    def pol_loss(elist):
        S, U, M, DT = pol_batch(elist); Dp = pol(S, U); l_tok = ((Dp - DT) ** 2).sum(-1)[M].mean()
        hs = [e["h"].to(dev) for e in elist]; dests = [U[b, :len(e["cuts"]) - 1, :D] + Dp[b, :len(e["cuts"]) - 1] for b, e in enumerate(elist)]
        preds = decode_all(hs, elist, dests); l_act = torch.stack([(p - torch.from_numpy((e["act"] - a_mean) / a_std).to(dev)).abs().mean() for e, p in zip(elist, preds)]).mean()
        if FT2:   # keep the decoder honest on TRUE destinations while it adapts to predicted ones
            preds_t = decode_all(hs, elist); l_act = l_act + torch.stack([(p - torch.from_numpy((e["act"] - a_mean) / a_std).to(dev)).abs().mean() for e, p in zip(elist, preds_t)]).mean()
        return l_tok, l_act
    @torch.no_grad()
    def pol_eval(elist, tag, roll_sub=1):
        pol.eval(); dec.eval(); nxt, n, roll, nr = 0.0, 0, 0.0, 0
        for i in range(0, len(elist), 8):
            el = elist[i:i + 8]; S, U, M, DT = pol_batch(el); Dp = pol(S, U); hs = [e["h"].to(dev) for e in el]
            dests = [U[b, :len(e["cuts"]) - 1, :D] + Dp[b, :len(e["cuts"]) - 1] for b, e in enumerate(el)]; preds = decode_all(hs, el, dests)
            for b, e in enumerate(el):
                c = e["cuts"]; K = len(c) - 1; A = (e["act"] - a_mean) / a_std; T = len(A); err = np.abs(preds[b].cpu().numpy() - A).mean(1)
                nxt += err[c[1]:].sum(); n += T - c[1]     # next-chunk error given the TRUE past tokens, excluding the first chunk
                if (i + b) % roll_sub: continue
                for k in range(1, K):   # token-autoregressive rollout of H_ROLL frames from the start of chunk k: predicted tokens fed back, true h_t and switch times
                    s = c[k]
                    if s + H_ROLL > T: break
                    Uc = U[b:b + 1, :k].clone(); out = []; t = s; kk = k
                    while t < s + H_ROLL and kk < K:
                        q = torch.cat([Uc, torch.zeros(1, 1, 2 * D, device=dev)], 1); q[0, -1, :D] = hs[b][c[kk]]; d_hat = pol(S[b:b + 1], q)[0, kk]
                        dest = hs[b][c[kk]] + d_hat; L = c[kk + 1] - c[kk]; hq = hs[b][c[kk]:c[kk + 1]][None]; pad = torch.zeros(1, L, dtype=torch.bool, device=dev)
                        out.append(dec(hq, dest[None], hs[b][c[kk]][None], d_hat[None], pad)[0].cpu().numpy()); Uc = torch.cat([Uc, torch.cat([hs[b][c[kk]], d_hat])[None, None]], 1); t += L; kk += 1
                    P = np.concatenate(out)[:H_ROLL]; roll += np.abs(P - A[s:s + len(P)]).mean(); nr += 1
        pol.train(); dec.train() if FT2 else None; r = dict(next_chunk_l1=float(nxt / max(n, 1)), rollout_l1=float(roll / max(nr, 1)), n_rollouts=nr); print(f"EVAL2[{tag}] {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})}", flush=True); return r
    t0 = time.time(); run = np.zeros(2)
    for step in range(1, STEPS2 + 1):
        el = [train[i] for i in rng.choice(len(train), BS, replace=False)]; l_tok, l_act = pol_loss(el); loss = l_tok + l_act
        opt2.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in groups2 for p in g["params"]], 1.0); opt2.step(); sched2.step(); run += [l_tok.item(), l_act.item()]
        if step % 50 == 0: print(f"s2 step {step} tok {run[0]/50:.3f} act {run[1]/50:.4f}  {time.time()-t0:.0f}s", flush=True); run[:] = 0
        if step % EVAL_EVERY2 == 0 or step == STEPS2:
            rv = pol_eval(val, "val"); rh = pol_eval(held, "held-out", ROLL_SUB); log["stage2"].append(dict(step=step, val=rv, held=rh)); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
    torch.save(dict(pol=pol.state_dict(), dec=dec.state_dict(), ft2=FT2), os.path.join(OUT, "policy.pt")); log["ft2"] = FT2; log["dest_noise"] = DEST_NOISE; json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1); print("DONE run", flush=True)
