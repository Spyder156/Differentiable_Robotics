"""Export the planner targets of a tokenizer_train5 run: for every episode and chunk k, (episode, task, frame s_k, length n_k,
z_start (D), Delta_k (D)) in the run's own surface. These are what a planner head on another backbone must predict.
env: RUN. Output: <ROOT>/tokenizer5/<RUN>/targets.npz"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ["RUN"]; RD = os.path.join(ROOT, "tokenizer5", RUN); log = json.load(open(os.path.join(RD, "log.json"))); cfg = log["cfg"]
for k, v in [("CUTS", cfg["cuts"]), ("SEG_LEN", cfg["seg_len"]), ("PROM", cfg["prom"]), ("W", "-".join(map(str, cfg["W"]))), ("DECODER", cfg["decoder"]), ("DEC_LAYERS", cfg["dec_layers"]), ("ALPHA", cfg["alpha"]), ("USE_LANG", cfg.get("lang", 0)), ("TASK_EMB", cfg.get("task_emb", 1)), ("RUN", RUN)]: os.environ[k] = str(v)
import tokenizer_train5 as T5
dev = "cuda"; D = T5.D; eps = T5.load_data(); nz = np.load(os.path.join(RD, "norm.npz")); x_mean, x_std = nz["x_mean"], nz["x_std"]
surf = T5.Surface().to(dev).eval(); surf.load_state_dict(torch.load(os.path.join(RD, "model.pt"), map_location=dev)["surf"]); TEXT = np.load(os.path.join(ROOT, "text_clip.npz")) if cfg.get("lang") else None
rows = []
with torch.no_grad():
    for e in eps:
        x = torch.from_numpy((e["x"].astype(np.float32) - x_mean) / x_std)[None].to(dev); kw = {} if TEXT is None else dict(words=torch.from_numpy(TEXT["tokens"][[e["task"]]].astype(np.float32)).to(dev), wmask=torch.from_numpy(TEXT["mask"][[e["task"]]]).to(dev))
        z = surf(x, torch.ones(1, len(e["x"]), dtype=torch.bool, device=dev), **kw)[0].cpu().numpy(); c = e["cuts"]
        for s, t in zip(c[:-1], c[1:]): rows.append((e["ep"], e["task"], s, t - s, z[s], z[t - 1] - z[s]))
np.savez(os.path.join(RD, "targets.npz"), episode=np.array([r[0] for r in rows]), task=np.array([r[1] for r in rows]), start=np.array([r[2] for r in rows]), length=np.array([r[3] for r in rows]), z_start=np.stack([r[4] for r in rows]).astype(np.float32), delta=np.stack([r[5] for r in rows]).astype(np.float32))
print("targets", len(rows), "chunks from", len(eps), "episodes; |delta| median", float(np.median(np.linalg.norm(np.stack([r[5] for r in rows]), axis=1))), flush=True)
