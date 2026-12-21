"""Plumbing: the online DINO feature code (sim_eval.features without the resize) must reproduce the stored training features."""
import os, json, numpy as np, torch, torch.nn.functional as F
from transformers import Dinov2Model
dev = "cuda"; ROOT = "/workspace/aktok"; FR = os.path.join(ROOT, "frames224"); index = json.load(open(os.path.join(FR, "index.json"))); img = np.load(os.path.join(FR, "all_img.npy"), mmap_mode="r")
dino = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(dev); MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def feat224(im):
    x = torch.from_numpy(np.ascontiguousarray(im)).to(dev).permute(2, 0, 1)[None].float() / 255.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): h = dino(pixel_values=(x - MEAN) / STD).last_hidden_state.float()
    g = F.adaptive_avg_pool2d(h[:, 1:].reshape(1, 16, 16, 768).permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1).reshape(16 * 768); return torch.cat([h[0, 0], g]).cpu().numpy()
for n in [829, 0, 1261]:
    e = index[n]; z = np.load(os.path.join(ROOT, "frozen_feats", f"episode_{e['ep']:06d}.npz")); ref = np.concatenate([z["cls"][5].astype(np.float32), z["grid"][5].reshape(-1).astype(np.float32)])
    f = feat224(img[e["start"] + 5]); print(f"episode {e['ep']}: online vs stored features rel err {np.linalg.norm(f - ref) / np.linalg.norm(ref):.4f}  cos {float(f @ ref / np.linalg.norm(f) / np.linalg.norm(ref)):.5f}", flush=True)
