"""v5: the closed-loop-ready stack. Everything the controller needs at run time is causal.
 A  frozen DINOv2-B [cls ; 4x4 grid] (13056-d), smoothed CAUSALLY by an EMA (x~_t = a x_t + (1-a) x~_{t-1}, a = ALPHA) -> Linear 256.
    Chunk boundaries (training labels only) still come from the bidirectional Gaussian(SIGMA)-smoothed surface via chunk_turns.
 B  causal transformer -> z_t (LayerNormed).
 C  CUTS = turns_dino (PROM, W) | fixed (SEG_LEN).
 D  DECODER = dest : token Delta_k = z_end - z_start; a_t = G(z_t, z_end - z_t) (v4 destination decoder, re-reads the state every frame)
             slot : token Z_k = MLP([mean z ; z_end - z_start ; log n]); a_t = Head(Z_k, phase(frames since chunk start)) (v3 time-slot
                    decoder = an open-loop action chunk, the way ACT/pi0.5 execute: nothing inside the chunk reads the camera)
 E  policy: Delta_hat_{k+1} (dest) or (Z_hat, log n_hat) (slot) from [task embedding + z_0 ; (z_start, token)_1..k]; trained jointly with
    the decoder (FT2) after stage 1. Task id is the stand-in for language in the in-distribution benchmark.
Outputs in <ROOT>/tokenizer5/<RUN>/: model.pt (surf, dec), policy.pt (pol, dec), norm.npz, log.json.
"""
import os, json, glob, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from chunk_turns import chunk_turns
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); FEAT = os.path.join(ROOT, "frozen_feats")
CUTS = os.environ.get("CUTS", "turns_dino"); SEG_LEN = int(os.environ.get("SEG_LEN", "10")); SIGMA = float(os.environ.get("SIGMA", "4")); ALPHA = float(os.environ.get("ALPHA", "0.25"))
PROM = float(os.environ.get("PROM", "0.1")); W = tuple(int(x) for x in os.environ.get("W", "5").split("-")); DECODER = os.environ.get("DECODER", "dest")
STEPS = int(os.environ.get("STEPS", "1500")); STEPS2 = int(os.environ.get("STEPS2", "1500")); BS = int(os.environ.get("BS", "16")); LR = float(os.environ.get("LR", "3e-4")); EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "250"))
EVAL_EVERY2 = int(os.environ.get("EVAL_EVERY2", "500")); FT2 = int(os.environ.get("FT2", "1")); DEC_LAYERS = int(os.environ.get("DEC_LAYERS", "2")); N_TASKS = 40
SEED = int(os.environ.get("SEED", "0")); RUN = os.environ.get("RUN", f"tok6_{DECODER}_{CUTS}"); OUT = os.path.join(ROOT, "tokenizer5", RUN); os.makedirs(OUT, exist_ok=True)
STAGE = os.environ.get("STAGE", "12"); BASE = os.path.join(ROOT, "tokenizer5", os.environ.get("BASE", RUN))   # STAGE=2: reuse BASE's stage-1 model
POLICY = os.environ.get("POLICY", "plain"); LEN = int(os.environ.get("LEN", "0"))
LANG = int(os.environ.get("USE_LANG", "0")); TASK_EMB = int(os.environ.get("TASK_EMB", "1"))   # USE_LANG=1: the mixer attends to the task sentence's CLIP tokens (language-aware surface); TASK_EMB=0: no task-id crutch in the policy
TEXT = np.load(os.path.join(ROOT, "text_clip.npz")) if LANG else None   # LEN=1: the dest policy also predicts log(chunk length) as a time budget for the move at run time   # refine: the policy also learns to predict the END of the current move from a partial observation of it (z_start, z_t - z_start), so the destination can be refined every frame at run time
torch.manual_seed(SEED); rng = np.random.default_rng(SEED); dev = "cuda" if torch.cuda.is_available() else "cpu"; D = 256
TAU_P = [4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
def ema(x, a):   # causal smoothing, x (T,F) -> (T,F); identical to the online filter in the controller
    y = np.empty_like(x); y[0] = x[0]
    for t in range(1, len(x)): y[t] = a * x[t] + (1 - a) * y[t - 1]
    return y
def load_data():
    t0 = time.time(); eps = []
    for f in sorted(glob.glob(os.path.join(FEAT, "episode_*.npz"))):
        z = np.load(f); x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], axis=1); T = len(x)
        if CUTS == "turns_dino": cuts = chunk_turns(gaussian_filter1d(x, sigma=SIGMA, axis=0, mode="nearest"), PROM, 5, W)
        elif CUTS == "fixed": cuts = list(range(0, T, SEG_LEN)) + [T] if T % SEG_LEN else list(range(0, T + 1, SEG_LEN))
        else: raise ValueError(CUTS)
        eps.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), x=ema(x, ALPHA).astype(np.float16), act=z["actions"].astype(np.float32), cuts=cuts))
    print(f"loaded {len(eps)} episodes in {time.time()-t0:.0f}s", flush=True); return eps
def sinus(t, periods): ang = 2 * math.pi * t[:, None] / torch.tensor(periods, device=t.device)[None]; return torch.cat([torch.sin(ang), torch.cos(ang)], 1)
class Surface(nn.Module):
    """B: causal mixing over the frames; with LANG the sequence is [words ; frames]: words attend to words, frame t attends to all
    words and to frames <= t. Words come from a frozen CLIP text tower (512-d per token)."""
    def __init__(self):
        super().__init__(); self.inp = nn.Sequential(nn.Linear(13056, D), nn.LayerNorm(D)); self.pos = nn.Linear(10, D); self.txt = nn.Sequential(nn.Linear(512, D), nn.LayerNorm(D)); self.txt_type = nn.Parameter(torch.zeros(D))
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.mix = nn.TransformerEncoder(layer, 3); self.out = nn.LayerNorm(D)
    def forward(self, x, mask, words=None, wmask=None):   # words (B,L,512), wmask (B,L) True = real token
        B_, T = x.shape[:2]; t = torch.arange(T, device=x.device).float(); h = self.inp(x) + self.pos(sinus(t, [32.0, 64.0, 128.0, 256.0, 512.0]))[None]
        if words is None:
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1); return self.out(self.mix(h, mask=causal, src_key_padding_mask=~mask))
        L = words.shape[1]; w = self.txt(words) + self.txt_type; seq = torch.cat([w, h], 1); N = L + T
        am = torch.zeros(N, N, dtype=torch.bool, device=x.device); am[:L, L:] = True                                   # words do not see frames
        am[L:, L:] = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)                                 # frames: causal among frames, all words visible
        return self.out(self.mix(seq, mask=am, src_key_padding_mask=torch.cat([~wmask, ~mask], 1))[:, L:])
class DestDecoder(nn.Module):
    def __init__(self):
        super().__init__(); self.q = nn.Linear(2 * D, D); self.m = nn.Linear(D, D); self.s = nn.Linear(D, D)
        layer = nn.TransformerDecoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.dec = nn.TransformerDecoder(layer, DEC_LAYERS); self.a = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 7))
    def forward(self, hq, hend, hstart, pad):
        q = self.q(torch.cat([hq, hend[:, None] - hq], -1)); mem = torch.stack([self.m(hend - hstart), self.s(hstart)], 1); L = hq.shape[1]
        causal = torch.triu(torch.ones(L, L, device=hq.device, dtype=torch.bool), 1); return self.a(self.dec(q, mem, tgt_mask=causal, tgt_key_padding_mask=pad))
class SlotDecoder(nn.Module):   # open-loop chunk: token -> actions indexed by time slot
    def __init__(self):
        super().__init__(); self.tok = nn.Sequential(nn.Linear(2 * D + 1, D), nn.GELU(), nn.Linear(D, D)); self.head = nn.Sequential(nn.Linear(D + 2 * len(TAU_P), 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 7))
    def token(self, hq, pad):   # (N,L,D) padded chunk frames -> Z (N,D)
        n = (~pad).sum(1).clamp(min=1); mean = (hq * (~pad)[..., None]).sum(1) / n[:, None]; last = hq[torch.arange(len(hq)), n - 1]
        return self.tok(torch.cat([mean, last - hq[:, 0], torch.log(n.float())[:, None]], 1))
    def forward(self, Z, L):   # Z (N,D), L frames -> (N,L,7)
        tau = torch.arange(L, device=Z.device).float(); phi = sinus(tau, TAU_P); return self.head(torch.cat([Z[:, None].expand(-1, L, -1), phi[None].expand(len(Z), -1, -1)], -1))
def pack_chunks(hs, elist):
    idx = [(b, s, e) for b, e_ in enumerate(elist) for s, e in zip(e_["cuts"][:-1], e_["cuts"][1:])]; L = max(e - s for _, s, e in idx); N = len(idx)
    hq = hs[0].new_zeros(N, L, D); pad = torch.ones(N, L, dtype=torch.bool, device=hs[0].device); hstart = hs[0].new_zeros(N, D); hend = hs[0].new_zeros(N, D)
    for n, (b, s, e) in enumerate(idx): hq[n, :e - s] = hs[b][s:e]; pad[n, :e - s] = False; hstart[n] = hs[b][s]; hend[n] = hs[b][e - 1]
    return hq, hend, hstart, pad, idx
class Policy(nn.Module):
    def __init__(self, out_dim):
        super().__init__(); self.pos = nn.Embedding(128, D); self.scene = nn.Linear(D, D); self.task = nn.Embedding(N_TASKS, D); self.inp = nn.Linear(2 * D, D); self.partial = nn.Parameter(torch.zeros(D))
        layer = nn.TransformerEncoderLayer(D, 4, 512, dropout=0.1, batch_first=True, norm_first=True); self.net = nn.TransformerEncoder(layer, 3); self.out = nn.Linear(D, out_dim)
    def forward(self, task, scene, U, partial=None):
        """task (B,) long; scene (B,D); U (B,K,2D) = [z_start ; token]; prediction at position k-1 = token_k from [task+scene, U_<k].
        partial (B,2D) optional = [z_start ; z_t - z_start] of the move in progress: appended as a marked entry; the prediction at the last position is then the END of that move."""
        B_, K, _ = U.shape; x = torch.cat([(self.scene(scene) + (self.task(task) if TASK_EMB else 0))[:, None], self.inp(U[:, :-1])], 1)
        if partial is not None: x = torch.cat([x, (self.inp(partial) + self.partial)[:, None]], 1); K = K + 1
        x = x + self.pos(torch.arange(K, device=U.device))[None]; mask = torch.triu(torch.ones(K, K, device=U.device, dtype=torch.bool), 1); return self.out(self.net(x, mask=mask))
if __name__ == "__main__":
    eps = load_data(); pool = [e for e in eps if e["task"] >= 10]; held = [e for e in eps if e["task"] < 10]
    _perm = np.random.default_rng(1).permutation(len(pool)); n_val = int(0.1 * len(pool)); val = [pool[i] for i in _perm[:n_val]]; train = [pool[i] for i in _perm[n_val:]]
    Xm = np.concatenate([e["x"][::7].astype(np.float32) for e in train]); x_mean, x_std = Xm.mean(0), Xm.std(0) + 1e-3; del Xm
    A_all = np.concatenate([e["act"] for e in train]); a_mean, a_std = A_all.mean(0), A_all.std(0) + 1e-6; a_mean[6] = 0; a_std[6] = 1
    np.savez(os.path.join(OUT, "norm.npz"), x_mean=x_mean, x_std=x_std, a_mean=a_mean, a_std=a_std)
    nch = [len(e["cuts"]) - 1 for e in eps]; lens = np.concatenate([np.diff(e["cuts"]) for e in eps])
    cfg = dict(lang=LANG, task_emb=TASK_EMB, cuts=CUTS, seg_len=SEG_LEN, prom=PROM, W=list(W), sigma=SIGMA, alpha=ALPHA, decoder=DECODER, dec_layers=DEC_LAYERS, seed=SEED, ft2=FT2, chunks_median=float(np.median(nch)), len_p10=float(np.percentile(lens, 10)), len_median=float(np.median(lens)), len_p90=float(np.percentile(lens, 90)))
    print(json.dumps(cfg), flush=True)
    surf = Surface().to(dev); dec = (DestDecoder() if DECODER == "dest" else SlotDecoder()).to(dev); params = list(surf.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    def batch(elist):
        T = max(len(e["x"]) for e in elist); X = np.zeros((len(elist), T, 13056), np.float32); M = np.zeros((len(elist), T), bool)
        for b, e in enumerate(elist): n = len(e["x"]); X[b, :n] = (e["x"].astype(np.float32) - x_mean) / x_std; M[b, :n] = True
        return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev)
    def words_of(elist):
        if not LANG: return {}
        ids = [e["task"] for e in elist]; return dict(words=torch.from_numpy(TEXT["tokens"][ids].astype(np.float32)).to(dev), wmask=torch.from_numpy(TEXT["mask"][ids]).to(dev))
    def decode_all(hs, elist, pred_tok=None):
        """per-frame actions for every episode. pred_tok: optional list of per-episode predicted tokens (K, D[+1]) replacing the true ones."""
        hq, hend, hstart, pad, idx = pack_chunks(hs, elist); N, L = hq.shape[:2]
        if DECODER == "dest":
            if pred_tok is not None:
                k = 0
                for b, e in enumerate(elist): K = len(e["cuts"]) - 1; hend[k:k + K] = hstart[k:k + K] + pred_tok[b][:K, :D]; k += K
            A = dec(hq, hend, hstart, pad)
        else:
            Z = dec.token(hq, pad)
            if pred_tok is not None: Z = torch.cat([pred_tok[b][:len(e["cuts"]) - 1, :D] for b, e in enumerate(elist)])
            A = dec(Z, L)
        out = [hs[b].new_zeros(len(e["x"]), 7) for b, e in enumerate(elist)]
        for n, (b, s, e) in enumerate(idx): out[b][s:e] = A[n, :e - s]
        return out
    def run_batch(elist):
        X, M = batch(elist); H = surf(X, M, **words_of(elist)); hs = [H[b, :len(e["x"])] for b, e in enumerate(elist)]; preds = decode_all(hs, elist); losses, errs = [], []
        for e, p in zip(elist, preds): err = (p - torch.from_numpy((e["act"] - a_mean) / a_std).to(dev)).abs(); losses.append(err.mean()); errs.append(err.mean(1))
        return torch.stack(losses).mean(), errs
    def evaluate(elist, tag):
        surf.eval(); dec.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(elist), 8):
                _, errs = run_batch(elist[i:i + 8]); tot += sum(float(pf.sum()) for pf in errs); n += sum(len(pf) for pf in errs)
        surf.train(); dec.train(); r = dict(l1=float(tot / n)); print(f"EVAL1[{tag}] {json.dumps(r)}", flush=True); return r
    log = dict(cfg=cfg, stage1=[], stage2=[]); best = (9e9, None); t0 = time.time(); run = 0.0
    if STAGE == "2":
        import shutil; log = json.load(open(os.path.join(BASE, "log.json"))); log["stage2"] = []; log["base"] = os.path.basename(BASE); log["cfg"]["policy"] = POLICY
        if BASE != OUT: shutil.copy(os.path.join(BASE, "model.pt"), os.path.join(OUT, "model.pt"))
        print("stage 1 skipped: loading", BASE, flush=True)
    for step in (range(1, STEPS + 1) if STAGE != "2" else []):
        el = [train[i] for i in rng.choice(len(train), BS, replace=False)]; loss, _ = run_batch(el)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); run += loss.item()
        if step % 50 == 0: print(f"s1 step {step} train L1 {run/50:.4f}  {time.time()-t0:.0f}s", flush=True); run = 0.0
        if step % EVAL_EVERY == 0 or step == STEPS:
            rv = evaluate(val, "val"); rh = evaluate(held, "held-out"); log["stage1"].append(dict(step=step, val=rv, held=rh)); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
            if rv["l1"] < best[0]: best = (rv["l1"], step); log["stage1_best_step"] = step; torch.save(dict(surf=surf.state_dict(), dec=dec.state_dict()), os.path.join(OUT, "model.pt"))
    ck = torch.load(os.path.join(OUT, "model.pt")); surf.load_state_dict(ck["surf"]); dec.load_state_dict(ck["dec"]); surf.eval(); dec.eval()
    for p in surf.parameters(): p.requires_grad_(False)
    for p in dec.parameters(): p.requires_grad_(bool(FT2))
    print(f"stage 1 done; best val step {best[1]}", flush=True)
    with torch.no_grad():
        for i in range(0, len(eps), 8):
            el = eps[i:i + 8]; X, M = batch(el); H = surf(X, M, **words_of(el))
            for b, e in enumerate(el): e["h"] = H[b, :len(e["x"])].cpu()
    # ---------------- stage 2: policy (+ decoder fine-tuning)
    out_dim = D + 1 if (DECODER != "dest" or LEN) else D; log["cfg"]["len_head"] = int(out_dim == D + 1)
    pol = Policy(out_dim).to(dev); groups2 = [dict(params=list(pol.parameters()), lr=LR)] + ([dict(params=list(dec.parameters()), lr=0.3 * LR)] if FT2 else [])
    opt2 = torch.optim.AdamW(groups2, weight_decay=0.01); sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS2) / STEPS2)))
    def true_tokens(e):   # (K, 2D) = [z_start ; token], target (K, out_dim)
        h = e["h"]; c = e["cuts"]; hs_ = torch.stack([h[s] for s in c[:-1]]); he_ = torch.stack([h[t - 1] for t in c[1:]])
        if DECODER == "dest": tok = he_ - hs_; tgt = torch.cat([tok, torch.log(torch.tensor(np.diff(c), dtype=torch.float32))[:, None]], 1) if LEN else tok
        else:
            with torch.no_grad():
                hq, hend, hstart, pad, _ = pack_chunks([h.to(dev)], [e]); tok = dec.token(hq, pad).cpu()
            tgt = torch.cat([tok, torch.log(torch.tensor(np.diff(c), dtype=torch.float32))[:, None]], 1)
        return torch.cat([hs_, tok], 1), tgt
    def pol_batch(elist):
        K = max(len(e["cuts"]) - 1 for e in elist); U = torch.zeros(len(elist), K, 2 * D); M = torch.zeros(len(elist), K, dtype=torch.bool); TG = torch.zeros(len(elist), K, out_dim)
        S = torch.stack([e["h"][0] for e in elist]); TK = torch.tensor([e["task"] for e in elist])
        for b, e in enumerate(elist): u, tg = true_tokens(e); U[b, :len(u)] = u; M[b, :len(u)] = True; TG[b, :len(u)] = tg
        return TK.to(dev), S.to(dev), U.to(dev), M.to(dev), TG.to(dev)
    def refine_loss(elist):
        """pick one chunk k and one frame t inside it per episode; predict the full move Delta_k from [past tokens, partial (z_start, z_t - z_start)]"""
        TK, S, U, M, TG = pol_batch(elist); parts, tgts, Us = [], [], []
        for b, e in enumerate(elist):
            c = e["cuts"]; K = len(c) - 1; k = int(rng.integers(0, K)); t = int(rng.integers(c[k], c[k + 1])); h = e["h"]
            parts.append(torch.cat([h[c[k]], h[t] - h[c[k]]])); tgts.append(TG[b, k]); Uk = torch.zeros(K, 2 * D, device=dev); Uk[:k] = U[b, :k]; Us.append((Uk, k))
        Kmax = max(k for _, k in Us) + 2; Ub = torch.zeros(len(elist), Kmax, 2 * D, device=dev)
        for b, (Uk, k) in enumerate(Us): Ub[b, :k] = Uk[:k]
        # each episode's partial entry must sit right after its k past tokens: run per distinct k (small batch, fine)
        loss = 0.0; n = 0
        for kk in sorted(set(k for _, k in Us)):
            ids = [b for b, (_, k) in enumerate(Us) if k == kk]   # Policy drops the last row of U, so pass kk past tokens plus one dummy row
            Pp = pol(TK[ids], S[ids], Ub[ids, :kk + 1] if kk > 0 else torch.zeros(len(ids), 1, 2 * D, device=dev), torch.stack([parts[b] for b in ids]).to(dev))[:, -1]
            tg = torch.stack([tgts[b] for b in ids]); loss = loss + ((Pp[:, :tg.shape[1]] - tg) ** 2).sum(-1).sum(); n += len(ids)
        return loss / n
    def pol_loss(elist):
        TK, S, U, M, TG = pol_batch(elist); P = pol(TK, S, U); l_tok = ((P - TG) ** 2).sum(-1)[M].mean(); hs = [e["h"].to(dev) for e in elist]
        if POLICY == "refine": l_tok = l_tok + refine_loss(elist)
        preds = decode_all(hs, elist, [P[b] for b in range(len(elist))]); A = [torch.from_numpy((e["act"] - a_mean) / a_std).to(dev) for e in elist]
        l_act = torch.stack([(p - a).abs().mean() for p, a in zip(preds, A)]).mean()
        if FT2: preds_t = decode_all(hs, elist); l_act = l_act + torch.stack([(p - a).abs().mean() for p, a in zip(preds_t, A)]).mean()
        return l_tok, l_act
    @torch.no_grad()
    def pol_eval(elist, tag):
        pol.eval(); dec.eval(); nxt, n = 0.0, 0
        for i in range(0, len(elist), 8):
            el = elist[i:i + 8]; TK, S, U, M, TG = pol_batch(el); P = pol(TK, S, U); hs = [e["h"].to(dev) for e in el]; preds = decode_all(hs, el, [P[b] for b in range(len(el))])
            for b, e in enumerate(el): c = e["cuts"]; A = (e["act"] - a_mean) / a_std; err = np.abs(preds[b].cpu().numpy() - A).mean(1); nxt += err[c[1]:].sum(); n += len(A) - c[1]
        pol.train(); dec.train() if FT2 else None; r = dict(next_chunk_l1=float(nxt / max(n, 1))); print(f"EVAL2[{tag}] {json.dumps(r)}", flush=True); return r
    t0 = time.time(); run = np.zeros(2)
    for step in range(1, STEPS2 + 1):
        el = [train[i] for i in rng.choice(len(train), BS, replace=False)]; l_tok, l_act = pol_loss(el); loss = l_tok + l_act
        opt2.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in groups2 for p in g["params"]], 1.0); opt2.step(); sched2.step(); run += [l_tok.item(), l_act.item()]
        if step % 50 == 0: print(f"s2 step {step} tok {run[0]/50:.3f} act {run[1]/50:.4f}  {time.time()-t0:.0f}s", flush=True); run[:] = 0
        if step % EVAL_EVERY2 == 0 or step == STEPS2:
            rv = pol_eval(val, "val"); rh = pol_eval(held, "held-out"); log["stage2"].append(dict(step=step, val=rv, held=rh)); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
    torch.save(dict(pol=pol.state_dict(), dec=dec.state_dict()), os.path.join(OUT, "policy.pt")); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1); print("DONE run", flush=True)
