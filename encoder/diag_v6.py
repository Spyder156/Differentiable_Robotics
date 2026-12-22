"""Diagnostic for v6: what did the mixer's output surface become when the cuts were read from it? For val episodes: turning
angle per frame of z (jitter), cuts on z vs cuts on the smoothed input surface A (count, agreement within 4 frames), and the
same for the fixed-cut baseline's mixer (which never had cuts read from it). env: RUN (tokenizer6 run)."""
import os, sys, json, glob, numpy as np, torch
os.environ.setdefault("USE_LANG", "1"); os.environ.setdefault("TASK_EMB", "0"); os.environ.setdefault("LEN", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tokenizer_train5 as T5; from chunk_turns import chunk_turns
from scipy.ndimage import gaussian_filter1d
ROOT = T5.ROOT; dev = "cuda"; RUN = os.environ["RUN"]; RD = os.path.join(ROOT, "tokenizer6", RUN); cfg = json.load(open(os.path.join(RD, "log.json")))["cfg"]
nz = np.load(os.path.join(RD, "norm.npz")); x_mean, x_std = nz["x_mean"], nz["x_std"]; TEXT = np.load(os.path.join(ROOT, "text_clip.npz"))
surf = T5.Surface().to(dev).eval(); surf.load_state_dict(torch.load(os.path.join(RD, "model.pt"), map_location=dev)["surf"])
files = sorted(glob.glob(os.path.join(T5.FEAT, "episode_*.npz"))); rng = np.random.default_rng(0); pick = [f for f in files if int(np.load(f)["task_index"]) >= 10][::40][:30]
bend, nA, nZ, agree, nfix = [], [], [], [], []
with torch.no_grad():
    for f in pick:
        z0 = np.load(f); x = np.concatenate([z0["cls"].astype(np.float32), z0["grid"].reshape(len(z0["cls"]), -1).astype(np.float32)], 1); task = int(z0["task_index"])
        xe = T5.ema(x, cfg["alpha"]); X = torch.from_numpy((xe - x_mean) / x_std).float()[None].to(dev)
        z = surf(X, torch.ones(1, len(x), dtype=torch.bool, device=dev), words=torch.from_numpy(TEXT["tokens"][[task]].astype(np.float32)).to(dev), wmask=torch.from_numpy(TEXT["mask"][[task]]).to(dev))[0].cpu().numpy()
        d = np.diff(z, axis=0); a, b = d[:-1], d[1:]; bend.append(np.median(np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1)))))
        cA = chunk_turns(gaussian_filter1d(x, 4, axis=0, mode="nearest"), cfg["prom"], 5, tuple(cfg["W"]))[1:-1]; cZ = chunk_turns(z, cfg["prom"], 5, tuple(cfg["W"]))[1:-1]
        nA.append(len(cA)); nZ.append(len(cZ)); agree.append(np.mean([min([abs(c - a_) for a_ in cA] + [99]) <= 4 for c in cZ]) if cZ and cA else 0.0)
print(f"{RUN}: z turning angle per frame median {np.median(bend):.1f} deg | cuts per episode: on z {np.mean(nZ):.1f}, on A {np.mean(nA):.1f} | fraction of z-cuts within 4 frames of an A-cut {np.mean(agree):.2f}")
