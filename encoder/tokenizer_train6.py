"""v6: the chunking is chosen by the end loss. Mixer (language-aware, causal), destination decoder and next-move policy are trained
together from step 0. Cut positions are computed by the fixed, parameter-free turn rule (chunk_turns) on the MIXER'S OUTPUT z,
read from a slowly moving copy of the mixer (EMA, tau) with no gradient through the discrete cut positions. No geometric loss
touches the mixer: it is shaped only by (1) decoding every frame's action from (z_t, z_end - z_t) and (2) decoding every frame's
action from the destination the policy PREDICTS from the past moves. Both losses are per frame, so the token count cannot be gamed.
CUTS = turns_z (prominence PROM on z) | fixed (SEG_LEN) for the baseline under the identical joint training.
Logged every EVAL_EVERY steps on val/held-out: per-frame L1 (true destinations / predicted destinations), tokens per episode, lengths,
and where the loss-chosen cuts land relative to gripper flips and hand stops (a diagnostic only, never a target).
Outputs (compatible with sim_eval.py): <ROOT>/tokenizer6/<RUN>/model.pt (surf, dec), policy.pt (pol, dec), norm.npz, log.json."""
import os, sys, json, glob, time, math, copy
import numpy as np, torch, torch.nn as nn
os.environ.setdefault("USE_LANG", "1"); os.environ.setdefault("TASK_EMB", "0"); os.environ.setdefault("LEN", "1"); os.environ.setdefault("DECODER", "dest")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tokenizer_train5 as T5
from chunk_turns import chunk_turns
from scipy.ndimage import gaussian_filter1d
ROOT = T5.ROOT; D = T5.D; dev = T5.dev; FEAT = T5.FEAT
CUTS = os.environ.get("CUTS", "turns_z"); SEG_LEN = int(os.environ.get("SEG_LEN", "10")); PROM = float(os.environ.get("PROM", "0.05")); W = tuple(int(x) for x in os.environ.get("W", "5").split("-"))
STEPS = int(os.environ.get("STEPS", "3000")); BS = int(os.environ.get("BS", "16")); LR = float(os.environ.get("LR", "3e-4")); EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "500")); TAU = float(os.environ.get("TAU", "0.99")); W_TOK = float(os.environ.get("W_TOK", "1.0"))
ROLL = int(os.environ.get("ROLL", "0")); W_ROLL = float(os.environ.get("W_ROLL", "1.0"))   # ROLL=R>0: token-autoregressive rollout loss over R consecutive moves (the policy's own predictions replace the true tokens in its history; observations stay teacher-forced); errors compound through the history, which is what the closed loop punishes
SEED = int(os.environ.get("SEED", "0")); RUN = os.environ.get("RUN", f"tok8_{CUTS}"); OUT = os.path.join(ROOT, "tokenizer6", RUN); os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
def load_data():
    t0 = time.time(); eps = []
    for f in sorted(glob.glob(os.path.join(FEAT, "episode_*.npz"))):
        z = np.load(f); x = np.concatenate([z["cls"].astype(np.float32), z["grid"].reshape(len(z["cls"]), -1).astype(np.float32)], axis=1); T = len(x)
        eps.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), x=T5.ema(x, T5.ALPHA).astype(np.float16), act=z["actions"].astype(np.float32), state=z["state"].astype(np.float32), cuts=[0, T]))
    print(f"loaded {len(eps)} episodes in {time.time()-t0:.0f}s", flush=True); return eps
def fixed_cuts(T): return list(range(0, T, SEG_LEN)) + [T] if T % SEG_LEN else list(range(0, T + 1, SEG_LEN))
def events(a): g = np.sign(a[:, 6]); return (np.where(np.diff(g) != 0)[0] + 1).tolist()
def eef_stops(st):
    sp = gaussian_filter1d(np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1), 1.5); thr = np.percentile(sp, 30); return [t for t in range(3, len(sp) - 3) if sp[t] < thr and sp[t] == sp[t - 3:t + 4].min()]
if __name__ == "__main__":
    eps = load_data(); pool = [e for e in eps if e["task"] >= 10]; held = [e for e in eps if e["task"] < 10]
    _perm = np.random.default_rng(1).permutation(len(pool)); n_val = int(0.1 * len(pool)); val = [pool[i] for i in _perm[:n_val]]; train = [pool[i] for i in _perm[n_val:]]
    Xm = np.concatenate([e["x"][::7].astype(np.float32) for e in train]); x_mean, x_std = Xm.mean(0), Xm.std(0) + 1e-3; del Xm
    A_all = np.concatenate([e["act"] for e in train]); a_mean, a_std = A_all.mean(0), A_all.std(0) + 1e-6; a_mean[6] = 0; a_std[6] = 1
    np.savez(os.path.join(OUT, "norm.npz"), x_mean=x_mean, x_std=x_std, a_mean=a_mean, a_std=a_std)
    TEXT = np.load(os.path.join(ROOT, "text_clip.npz"))
    cfg = dict(version=6, lang=1, task_emb=0, len_head=1, cuts=CUTS, seg_len=SEG_LEN, prom=PROM, W=list(W), alpha=T5.ALPHA, decoder="dest", dec_layers=T5.DEC_LAYERS, seed=SEED, tau=TAU, steps=STEPS, w_tok=W_TOK, roll=ROLL, w_roll=W_ROLL); print(json.dumps(cfg), flush=True)
    surf = T5.Surface().to(dev); dec = T5.DestDecoder().to(dev); pol = T5.Policy(D + 1).to(dev); surf_ema = copy.deepcopy(surf).eval()
    for p in surf_ema.parameters(): p.requires_grad_(False)
    params = list(surf.parameters()) + list(dec.parameters()) + list(pol.parameters()); opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    print("params %.1fM" % (sum(p.numel() for p in params) / 1e6), flush=True)
    def batch(elist):
        T = max(len(e["x"]) for e in elist); X = np.zeros((len(elist), T, 13056), np.float32); M = np.zeros((len(elist), T), bool)
        for b, e in enumerate(elist): n = len(e["x"]); X[b, :n] = (e["x"].astype(np.float32) - x_mean) / x_std; M[b, :n] = True
        return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev)
    def words_of(elist): ids = [e["task"] for e in elist]; return dict(words=torch.from_numpy(TEXT["tokens"][ids].astype(np.float32)).to(dev), wmask=torch.from_numpy(TEXT["mask"][ids]).to(dev))
    @torch.no_grad()
    def assign_cuts(elist, X, M, kw):
        """cuts from the slow copy of the mixer (stop-gradient by construction); fixed cuts for the baseline"""
        if CUTS == "fixed":
            for e in elist: e["cuts"] = fixed_cuts(len(e["x"]))
            return
        Ze = surf_ema(X, M, **kw)
        for b, e in enumerate(elist): e["cuts"] = chunk_turns(Ze[b, :len(e["x"])].float().cpu().numpy(), PROM, 5, W)
    def decode_all(hs, elist, dests=None):
        hq, hend, hstart, pad, idx = T5.pack_chunks(hs, elist)
        if dests is not None:
            k = 0
            for b, e in enumerate(elist): K = len(e["cuts"]) - 1; hend[k:k + K] = hstart[k:k + K] + dests[b][:K]; k += K
        A = dec(hq, hend, hstart, pad); out = [hs[b].new_zeros(len(e["x"]), 7) for b, e in enumerate(elist)]
        for n, (b, s, e) in enumerate(idx): out[b][s:e] = A[n, :e - s]
        return out
    def tokens_true(hs, elist):
        K = max(len(e["cuts"]) - 1 for e in elist); U = hs[0].new_zeros(len(elist), K, 2 * D); TG = hs[0].new_zeros(len(elist), K, D + 1); M = torch.zeros(len(elist), K, dtype=torch.bool, device=dev)
        for b, e in enumerate(elist):
            c = e["cuts"]; zs_ = torch.stack([hs[b][s] for s in c[:-1]]); ze_ = torch.stack([hs[b][t - 1] for t in c[1:]]); n = len(c) - 1
            U[b, :n] = torch.cat([zs_, ze_ - zs_], 1); TG[b, :n, :D] = ze_ - zs_; TG[b, :n, D] = torch.log(torch.tensor(np.diff(c), dtype=torch.float32, device=dev)); M[b, :n] = True
        return U, TG, M
    def step_losses(elist):
        X, M = batch(elist); kw = words_of(elist); assign_cuts(elist, X, M, kw); H = surf(X, M, **kw); hs = [H[b, :len(e["x"])] for b, e in enumerate(elist)]
        A = [torch.from_numpy((e["act"] - a_mean) / a_std).to(dev) for e in elist]
        preds = decode_all(hs, elist); l_dec = sum((p - a).abs().sum() for p, a in zip(preds, A)) / sum(len(a) for a in A) / 7              # per frame, true destinations
        U, TG, Mk = tokens_true(hs, elist); P = pol(torch.tensor([e["task"] for e in elist], device=dev), torch.stack([h[0] for h in hs]), U)
        l_tok = (((P[..., :D] - TG[..., :D].detach()) ** 2).sum(-1) + (P[..., D] - TG[..., D].detach()) ** 2)[Mk].mean()                          # policy regression on stop-gradient targets
        preds_p = decode_all(hs, elist, [P[b, :, :D] for b in range(len(elist))]); l_actp = sum((p - a).abs().sum() for p, a in zip(preds_p, A)) / sum(len(a) for a in A) / 7   # per frame, PREDICTED destinations: the end loss that reaches the mixer through the policy
        if ROLL > 0:   # autoregressive over tokens: from a random move k, predict moves k..k+R-1 feeding the policy its OWN predicted tokens; decode those moves with true z_t; per-frame L1 over the rolled frames
            task_t = torch.tensor([e["task"] for e in elist], device=dev); scene = torch.stack([h[0] for h in hs]); tot, nfr = 0.0, 0
            for b, e in enumerate(elist):
                c = e["cuts"]; K = len(c) - 1
                if K < 2: continue
                k0 = int(rng.integers(0, max(1, K - ROLL + 1))); Ub = U[b:b + 1, :K].clone(); dests = []
                for j in range(k0, min(K, k0 + ROLL)):
                    Pj = pol(task_t[b:b + 1], scene[b:b + 1], Ub[:, :j + 1])[0, j]; dests.append((j, Pj[:D])); Ub = Ub.clone(); Ub[0, j, D:] = Pj[:D]   # predicted token enters the history for the next prediction
                hq = torch.stack([torch.nn.functional.pad(hs[b][c[j]:c[j + 1]], (0, 0, 0, max(c[i + 1] - c[i] for i in range(K)) - (c[j + 1] - c[j]))) for j, _ in dests]); L = hq.shape[1]
                pad = torch.ones(len(dests), L, dtype=torch.bool, device=dev)
                for i, (j, _) in enumerate(dests): pad[i, :c[j + 1] - c[j]] = False
                hstart = torch.stack([hs[b][c[j]] for j, _ in dests]); hend = hstart + torch.stack([d_ for _, d_ in dests]); Ar = dec(hq, hend, hstart, pad)
                for i, (j, _) in enumerate(dests): n_ = c[j + 1] - c[j]; tot = tot + (Ar[i, :n_] - A[b][c[j]:c[j + 1]]).abs().sum(); nfr += n_
            l_roll = tot / max(nfr, 1) / 7
        else: l_roll = torch.zeros((), device=dev)
        return l_dec, l_tok, l_actp + W_ROLL * l_roll
    @torch.no_grad()
    def evaluate(elist, tag):
        surf.eval(); dec.eval(); pol.eval(); ld, lp, n = 0.0, 0.0, 0; nch, lens, hit, hitr, shit, shitr = [], [], [], [], [], []
        for i in range(0, len(elist), 8):
            el = elist[i:i + 8]; l_dec, _, l_actp = step_losses(el); T = sum(len(e["x"]) for e in el); ld += float(l_dec) * T; lp += float(l_actp) * T; n += T
            for e in el:
                c = e["cuts"]; T_ = len(e["x"]); nch.append(len(c) - 1); lens += np.diff(c).tolist(); inner = c[1:-1]; ev = events(e["act"]); st = eef_stops(e["state"])
                if inner:
                    rnd = [rng.choice(np.arange(1, T_ - 1), len(inner), replace=False) for _ in range(5)]
                    if ev: hit.append(np.mean([min(abs(x - f) for x in inner) <= 4 for f in ev])); hitr.append(np.mean([np.mean([min(abs(x - f) for x in r_) <= 4 for f in ev]) for r_ in rnd]))
                    if st: shit.append(np.mean([min(abs(x - f) for x in inner) <= 4 for f in st])); shitr.append(np.mean([np.mean([min(abs(x - f) for x in r_) <= 4 for f in st]) for r_ in rnd]))
        surf.train(); dec.train(); pol.train()
        r = dict(l1_true_dest=ld / n, l1_pred_dest=lp / n, chunks_median=float(np.median(nch)), len_p10=float(np.percentile(lens, 10)), len_median=float(np.median(lens)), len_p90=float(np.percentile(lens, 90)),
                 gripper_hit=float(np.mean(hit)) if hit else None, gripper_hit_random=float(np.mean(hitr)) if hitr else None, stop_hit=float(np.mean(shit)) if shit else None, stop_hit_random=float(np.mean(shitr)) if shitr else None)
        print(f"EVAL[{tag}] " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); return r
    log = dict(cfg=cfg, evals=[]); t0 = time.time(); run = np.zeros(3); best = (9e9, None)
    for step in range(1, STEPS + 1):
        el = [train[i] for i in rng.choice(len(train), BS, replace=False)]; l_dec, l_tok, l_actp = step_losses(el); loss = l_dec + l_actp + W_TOK * l_tok
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); run += [l_dec.item(), l_tok.item(), l_actp.item()]
        with torch.no_grad():
            for pe, p in zip(surf_ema.parameters(), surf.parameters()): pe.mul_(TAU).add_(p.detach(), alpha=1 - TAU)
        if step % 50 == 0: print(f"step {step} dec {run[0]/50:.4f} tok {run[1]/50:.2f} actp {run[2]/50:.4f}  chunks/ep {np.mean([len(e['cuts'])-1 for e in el]):.1f}  {time.time()-t0:.0f}s", flush=True); run[:] = 0
        if step % EVAL_EVERY == 0 or step == STEPS:
            rv = evaluate(val, "val"); rh = evaluate(held, "held-out"); log["evals"].append(dict(step=step, val=rv, held=rh)); json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
            if rv["l1_pred_dest"] < best[0]:
                best = (rv["l1_pred_dest"], step); log["best_step"] = step
                torch.save(dict(surf=surf.state_dict(), dec=dec.state_dict()), os.path.join(OUT, "model.pt")); torch.save(dict(pol=pol.state_dict(), dec=dec.state_dict()), os.path.join(OUT, "policy.pt"))
    json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1); print("DONE run", best, flush=True)
