"""Embed ALL 1693 episodes with a trained Inertia checkpoint -> <ROOT>/<RUN>/features_all/episode_XXXXXX.npz
(trained (T,2304) fp16, state, actions, task_index, episode_index). Input: third-person 224x224 frames from the memmap,
same preprocessing as training (ImageNet mean/std). Standalone: does not import eval_encoder (which runs its evaluation on import)."""
import os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import Dinov2Model
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ.get("RUN", "encoder_v1b"); STEP = int(os.environ.get("STEP", "6000")); dev = "cuda"
FR = os.path.join(ROOT, "frames224"); MM = os.path.join(FR, "all_img.npy"); index = json.load(open(os.path.join(FR, "index.json")))
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def to_input(x): return ((x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0) - MEAN) / STD
def pool_grid(t): B = t.shape[0]; g = t.reshape(B, 16, 16, -1).permute(0, 3, 1, 2); return F.adaptive_avg_pool2d(g, 4).permute(0, 2, 3, 1).reshape(B, 16, -1)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-base")
        self.head_cls = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 256)); self.head_grid = nn.Linear(768, 128)
    def forward(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state; return torch.cat([self.head_cls(h[:, 0]), self.head_grid(pool_grid(h[:, 1:])).flatten(1)], dim=1)
ck = torch.load(os.path.join(ROOT, RUN, f"{RUN}_step{STEP}.pt"), map_location="cpu")
enc = Encoder(); enc.backbone.load_state_dict(ck["backbone"]); enc.head_cls.load_state_dict(ck["head_cls"]); enc.head_grid.load_state_dict(ck["head_grid"]); enc = enc.eval().to(dev)
for p in enc.parameters(): p.requires_grad_(False)
img = np.load(MM, mmap_mode="r")
@torch.no_grad()
def embed(e, bs=96):
    out = []
    for i in range(e["start"], e["start"] + e["T"], bs):
        x = to_input(torch.from_numpy(np.ascontiguousarray(img[i:min(i + bs, e["start"] + e["T"])])))
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(enc(x).float().cpu())
    return torch.cat(out).numpy()
FEAT = os.path.join(ROOT, RUN, "features_all"); os.makedirs(FEAT, exist_ok=True); n = 0
for e in index:
    out = os.path.join(FEAT, f"episode_{e['ep']:06d}.npz")
    if os.path.exists(out): continue
    z = np.load(os.path.join(FR, f"episode_{e['ep']:06d}.npz")); h = embed(e)
    np.savez(out, trained=h.astype(np.float16), state=z["state"], actions=z["actions"], task_index=e["task"], episode_index=e["ep"]); n += 1
    if n % 100 == 0: print("exported", n, flush=True)
print("DONE export_all", RUN, STEP, n, flush=True)
