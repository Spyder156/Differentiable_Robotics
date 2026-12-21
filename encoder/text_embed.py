"""Frozen text encoder for the task sentences: CLIP ViT-B/32 text tower -> per-token hidden states (L, 512) + mask, one entry per
LIBERO task id (tasks.json). Saved to <ROOT>/text_clip.npz: tokens (40, 77, 512) float16, mask (40, 77) bool."""
import os, json, numpy as np, torch
from transformers import CLIPTokenizer, CLIPTextModel
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); dev = "cuda" if torch.cuda.is_available() else "cpu"
tasks = json.load(open(os.path.join(ROOT, "tasks.json"))); n = max(int(k) for k in tasks) + 1
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32"); m = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(dev)
sent = [tasks.get(str(i), "") for i in range(n)]; b = tok(sent, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(dev)
with torch.no_grad(): h = m(**b).last_hidden_state
np.savez(os.path.join(ROOT, "text_clip.npz"), tokens=h.cpu().numpy().astype(np.float16), mask=b["attention_mask"].bool().cpu().numpy(), sentences=np.array(sent))
print("text embeddings", h.shape, "example:", sent[24], "len", int(b["attention_mask"][24].sum()))
