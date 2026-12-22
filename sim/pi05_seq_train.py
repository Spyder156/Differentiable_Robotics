"""Sequence planner on pi0.5's frozen backbone: a causal transformer over the moves of an episode. Input at move k:
[W_c c_k ; W_z z_start_k ; W_d Delta_{k-1}] (c_k = pooled VLM prefix at the move start, from pi05_prefix{PTAG}.npz); output Delta_k and
log n_k. Same train/val split as the head. Output: <RD>/pi05_seq{PTAG}.pt / .json"""
import os, json, math, numpy as np, torch, torch.nn as nn
ROOT = "/workspace/aktok"; RUN = os.environ.get("RUN", "tok7_lang_turns_p005"); RD = os.path.join(ROOT, "tokenizer5", RUN); dev = "cuda"; D = 256; PTAG = os.environ.get("PTAG", ""); H = 512
T = np.load(os.path.join(RD, "targets.npz")); C = np.load(os.path.join(RD, f"pi05_prefix{PTAG}.npz"))["c"].astype(np.float32)
ep, task, zs, dl, ln = T["episode"], T["task"], T["z_start"], T["delta"], np.log(T["length"].astype(np.float32))
pool_eps = sorted(set(int(e) for e, t in zip(ep, task) if t >= 10)); perm = np.random.default_rng(1).permutation(len(pool_eps)); n_val = int(0.1 * len(pool_eps)); val_eps = set(pool_eps[i] for i in perm[:n_val])
c_mu, c_sd = C.mean(0), C.std(0) + 1e-3; Cn = (C - c_mu) / c_sd
episodes = {}
for i in np.argsort(ep, kind="stable"): episodes.setdefault(int(ep[i]), []).append(i)
train_eps = [e for e in episodes if task[episodes[e][0]] >= 10 and e not in val_eps]; vals = [e for e in episodes if e in val_eps]
class Seq(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Linear(2048, H); self.z = nn.Linear(D, H); self.d = nn.Linear(D, H); self.pos = nn.Embedding(64, H)
        layer = nn.TransformerEncoderLayer(H, 8, 1024, dropout=0.1, batch_first=True, norm_first=True); self.net = nn.TransformerEncoder(layer, 4); self.out = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, D + 1))
    def forward(self, c, z, dprev):   # (B,K,2048), (B,K,D), (B,K,D) -> (B,K,D+1); position k sees moves <= k
        K = c.shape[1]; x = self.c(c) + self.z(z) + self.d(dprev) + self.pos(torch.arange(K, device=c.device))[None]
        mask = torch.triu(torch.ones(K, K, device=c.device, dtype=torch.bool), 1); return self.out(self.net(x, mask=mask))
def batch(eps_list):
    K = max(len(episodes[e]) for e in eps_list); B = len(eps_list); c = torch.zeros(B, K, 2048); z = torch.zeros(B, K, D); dp = torch.zeros(B, K, D); y = torch.zeros(B, K, D + 1); m = torch.zeros(B, K, dtype=torch.bool)
    for b, e in enumerate(eps_list):
        idx = episodes[e]; n = len(idx); c[b, :n] = torch.from_numpy(Cn[idx]); z[b, :n] = torch.from_numpy(zs[idx]); y[b, :n, :D] = torch.from_numpy(dl[idx]); y[b, :n, D] = torch.from_numpy(ln[idx]); m[b, :n] = True
        dp[b, 1:n] = torch.from_numpy(dl[idx[:-1]])
    return c.to(dev), z.to(dev), dp.to(dev), y.to(dev), m.to(dev)
model = Seq().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01); rng = np.random.default_rng(0); best = (9e9, None)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, 4000) / 4000)))
for step in range(1, 4001):
    el = [train_eps[i] for i in rng.choice(len(train_eps), 32, replace=False)]; c, z, dp, y, m = batch(el); P = model(c, z, dp)
    loss = (((P[..., :D] - y[..., :D]) ** 2).sum(-1) + (P[..., D] - y[..., D]) ** 2)[m].mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % 500 == 0:
        model.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(vals), 32):
                c, z, dp, y, m = batch(vals[i:i + 32]); P = model(c, z, dp); tot += float(((P[..., :D] - y[..., :D]) ** 2).sum(-1)[m].sum()); n += int(m.sum())
        model.train(); l2 = tot / n; print(f"step {step} train {loss.item():.2f} | val delta L2 {l2:.2f} (MLP head 58.0, mean baseline 219)", flush=True)
        if l2 < best[0]: best = (l2, step); torch.save(dict(model=model.state_dict(), c_mu=c_mu, c_sd=c_sd), os.path.join(RD, f"pi05_seq{PTAG}.pt"))
json.dump(dict(val_delta_l2=best[0], step=best[1]), open(os.path.join(RD, f"pi05_seq{PTAG}.json"), "w")); print("DONE seq", best, flush=True)
