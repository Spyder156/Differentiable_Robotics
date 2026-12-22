"""Planner head on pi0.5's frozen backbone: MLP(c (2048) [; z_start (256)]) -> Delta (256) and log length. Trained on the training
suites (task >= 10), validated on the same 10% episode split as the tokeniser (seed 1 permutation of the training pool), so the
val numbers are comparable to our own policy's token error. Output: <RD>/pi05_head.pt and pi05_head.json."""
import os, json, numpy as np, torch, torch.nn as nn
ROOT = "/workspace/aktok"; RUN = os.environ.get("RUN", "tok7_lang_turns_p005"); RD = os.path.join(ROOT, "tokenizer5", RUN); dev = "cuda"; D = 256; PTAG = os.environ.get("PTAG", "")
T = np.load(os.path.join(RD, "targets.npz")); C = np.load(os.path.join(RD, f"pi05_prefix{PTAG}.npz"))["c"].astype(np.float32)
ep, task, zs, dl, ln = T["episode"], T["task"], T["z_start"], T["delta"], np.log(T["length"].astype(np.float32))
pool_eps = sorted(set(int(e) for e, t in zip(ep, task) if t >= 10)); perm = np.random.default_rng(1).permutation(len(pool_eps)); n_val = int(0.1 * len(pool_eps))
val_eps = set(pool_eps[i] for i in perm[:n_val]); is_train = np.array([t >= 10 and int(e) not in val_eps for e, t in zip(ep, task)]); is_val = np.array([int(e) in val_eps for e in ep])
USE_Z = int(os.environ.get("USE_Z", "1")); X = np.concatenate([C, zs], 1) if USE_Z else C; Y = np.concatenate([dl, ln[:, None]], 1)
mu, sd = X[is_train].mean(0), X[is_train].std(0) + 1e-3; Xn = (X - mu) / sd
head = nn.Sequential(nn.Linear(X.shape[1], 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, D + 1)).to(dev)
opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01); Xt = torch.from_numpy(Xn).to(dev); Yt = torch.from_numpy(Y).to(dev); tr = np.where(is_train)[0]; va = np.where(is_val)[0]; rng = np.random.default_rng(0)
base = float(((Yt[va, :D] - Yt[tr, :D].mean(0)) ** 2).sum(-1).mean())   # predict-the-mean baseline
best = (9e9, None)
for step in range(1, 6001):
    idx = rng.choice(tr, 256); P = head(Xt[idx]); loss = ((P[:, :D] - Yt[idx, :D]) ** 2).sum(-1).mean() + ((P[:, D] - Yt[idx, D]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        head.eval()
        with torch.no_grad(): Pv = head(Xt[va]); l2 = float(((Pv[:, :D] - Yt[va, :D]) ** 2).sum(-1).mean()); ll = float(((Pv[:, D] - Yt[va, D]) ** 2).mean())
        head.train(); print(f"step {step} train {loss.item():.2f} | val delta L2 {l2:.2f} (mean baseline {base:.2f}) | val log-len mse {ll:.3f}", flush=True)
        if l2 < best[0]: best = (l2, step); torch.save(dict(head=head.state_dict(), mu=mu, sd=sd, use_z=USE_Z), os.path.join(RD, f"pi05_head{PTAG}.pt"))
json.dump(dict(val_delta_l2=best[0], step=best[1], mean_baseline=base, n_train=int(is_train.sum()), n_val=int(is_val.sum()), use_z=USE_Z), open(os.path.join(RD, f"pi05_head{PTAG}.json"), "w"), indent=1); print("DONE head", best, flush=True)
