"""Export frozen DINOv2-B features for ALL LIBERO episodes: cls (768) + 4x4 pooled patch grid (16x768), fp16, one npz per episode."""
import os, json, numpy as np, torch, torch.nn.functional as F, time
from transformers import Dinov2Model
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); FR = os.path.join(ROOT, "frames224"); OUT = os.path.join(ROOT, "frozen_feats"); os.makedirs(OUT, exist_ok=True)
index = json.load(open(os.path.join(FR, "index.json"))); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r"); dev = "cuda"
m = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(dev)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
t0 = time.time()
with torch.no_grad():
    for n, e in enumerate(index):
        dst = os.path.join(OUT, f"episode_{e['ep']:06d}.npz")
        if os.path.exists(dst): continue
        cls, grid = [], []
        for i in range(e["start"], e["start"] + e["T"], 128):
            x = torch.from_numpy(np.ascontiguousarray(img[i:min(i + 128, e["start"] + e["T"])])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast("cuda", dtype=torch.bfloat16): h = m(pixel_values=(x - MEAN) / STD).last_hidden_state.float()
            cls.append(h[:, 0].cpu()); g = h[:, 1:].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2); grid.append(F.adaptive_avg_pool2d(g, 4).permute(0, 2, 3, 1).reshape(-1, 16, 768).cpu())
        z = np.load(os.path.join(FR, f"episode_{e['ep']:06d}.npz"))
        np.savez(dst, cls=torch.cat(cls).numpy().astype(np.float16), grid=torch.cat(grid).numpy().astype(np.float16), state=z["state"], actions=z["actions"], task_index=e["task"], episode_index=e["ep"])
        if n % 200 == 0: print(f"[{n+1}/{len(index)}] {time.time()-t0:.0f}s", flush=True)
print("DONE export", flush=True)
