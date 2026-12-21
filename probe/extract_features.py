"""Stage 0a: frozen DINOv2-B features for every frame of the selected LIBERO episodes.

Per episode -> one .npz on the HDD with
  cls_main   (T, 768)        float16   DINOv2-B CLS token, main (agentview) camera
  patch_main (T, 16, 768)    float16   patch tokens of the 16x16 grid average-pooled to 4x4, row-major
  cls_wrist, patch_wrist     same for the wrist camera
  state      (T, 8)          float32   LIBERO proprio: eef xyz (3), eef axis-angle (3), finger positions (2)
  actions    (T, 7)          float32   delta eef (6) + gripper command (-1 open, +1 close)
  timestamp  (T,)            float32   seconds, 10 fps, monotonic (checked)
  episode_index, task_index  int
Preprocessing: 256x256 PNG -> resize 224 (bicubic) -> ImageNet mean/std. bf16 autocast on GPU.
"""
import io, json, os, sys, time, glob
import numpy as np, torch, pyarrow.parquet as pq
from PIL import Image
from transformers import AutoModel

ROOT = "/media/raghav/HardDrive1/ActionTokenisation/data/libero_subset"
OUT = "/media/raghav/HardDrive1/ActionTokenisation/data/libero_subset/features_dinov2b"
os.makedirs(OUT, exist_ok=True)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

sel = json.load(open(os.path.join(ROOT, "selection.json")))
model = AutoModel.from_pretrained("facebook/dinov2-base").eval().cuda()

def decode(cells):
    arr = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB").resize((224, 224), Image.BICUBIC)) for c in cells])
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD

@torch.no_grad()
def feats(x, bs=64):
    cls, patch = [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(pixel_values=xb).last_hidden_state  # (b, 257, 768)
        c = h[:, 0].float()
        p = h[:, 1:].float().reshape(-1, 16, 16, 768).permute(0, 3, 1, 2)  # (b, 768, 16, 16)
        p = torch.nn.functional.adaptive_avg_pool2d(p, 4).permute(0, 2, 3, 1).reshape(-1, 16, 768)
        cls.append(c.cpu()); patch.append(p.cpu())
    return torch.cat(cls).numpy().astype(np.float16), torch.cat(patch).numpy().astype(np.float16)

t0 = time.time()
for n, e in enumerate(sel):
    ei = e["episode_index"]
    dst = os.path.join(OUT, f"episode_{ei:06d}.npz")
    if os.path.exists(dst):
        continue
    src = os.path.join(ROOT, f"data/chunk-{ei // 1000:03d}/episode_{ei:06d}.parquet")
    d = pq.read_table(src).to_pandas()
    ts = d["timestamp"].to_numpy().astype(np.float32)
    assert np.all(np.diff(ts) > 0), f"timestamps not monotonic in episode {ei}"
    assert len(d) == e["length"], f"length mismatch episode {ei}: {len(d)} vs {e['length']}"
    cm, pm = feats(decode(d["image"].tolist()))
    cw, pw = feats(decode(d["wrist_image"].tolist()))
    np.savez(dst, cls_main=cm, patch_main=pm, cls_wrist=cw, patch_wrist=pw,
             state=np.stack(d["state"].to_numpy()).astype(np.float32), actions=np.stack(d["actions"].to_numpy()).astype(np.float32),
             timestamp=ts, episode_index=np.int64(ei), task_index=np.int64(d["task_index"].iloc[0]))
    print(f"[{n+1}/{len(sel)}] episode {ei} T={len(d)} cls {cm.shape} patch {pm.shape}  {time.time()-t0:.0f}s", flush=True)
print("DONE")
