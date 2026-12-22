"""Planner features from pi0.5's backbone: for every chunk start in targets.npz, run the frozen VLM prefix (both cameras, state,
task sentence, exactly as the policy does at inference) and pool the last hidden state over the valid prefix tokens.
Output: <RD>/pi05_prefix.npz with c (N, 2048) float16 aligned with targets.npz rows. Reads frames from the raw dataset
(physical-intelligence/libero parquet; images stored in the dataset orientation, 256x256 PNG)."""
import os, io, sys, json, glob, numpy as np, torch, pyarrow.parquet as pq
from PIL import Image
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors
ROOT = "/workspace/aktok"; RUN = os.environ.get("RUN", "tok7_lang_turns_p005"); RD = os.path.join(ROOT, "tokenizer5", RUN); DATA = "/workspace/data/libero_full"; POL = os.environ.get("POLICY", "lerobot/pi05_libero"); PTAG = os.environ.get("PTAG", ""); dev = torch.device("cuda"); BS = 16
T = np.load(os.path.join(RD, "targets.npz")); tasks = {int(k): v for k, v in json.load(open(os.path.join(ROOT, "tasks.json"))).items()}
policy = PI05Policy.from_pretrained(POL).to(dev).eval(); pre, _ = make_pre_post_processors(policy.config, POL, preprocessor_overrides={"device_processor": {"device": str(dev)}})
model = policy.model
def to_t(img): return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)
@torch.no_grad()
def prefix_pool(batch):
    """mean of the VLM prefix last hidden state over valid tokens, after the policy's own preprocessing (resize/pad, [-1,1], tokenisation)."""
    b = pre(batch); images, img_masks = policy._preprocess_images(b); states, state_masks = policy._prepare_memory_states(b)
    tokens, masks = b["observation.language.tokens"], b["observation.language.attention_mask"]
    embs, pad_masks, att_masks = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
    att2d = make_att_2d_masks(pad_masks, att_masks); pos = torch.cumsum(pad_masks, dim=1) - 1
    att4d = model._prepare_attention_masks_4d(att2d, dtype=embs.dtype if model.use_typed_attention_masks else None)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    (out, _), _ = model.paligemma_with_expert.forward(attention_mask=att4d, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=False)
    m = pad_masks.float()[..., None]; return ((out.float() * m).sum(1) / m.sum(1)).cpu()
# episode files: one parquet per episode
files = {int(os.path.basename(f).split("_")[1].split(".")[0]): f for f in glob.glob(os.path.join(DATA, "data", "*", "episode_*.parquet"))}
print("parquet episodes", len(files), "targets", len(T["episode"]), flush=True)
cache = {}; feats = np.zeros((len(T["episode"]), 2048), np.float16); order = np.argsort(T["episode"], kind="stable")
batch_rows = []
def flush():
    if not batch_rows: return
    B = {"observation.images.image": torch.stack([r[1] for r in batch_rows]), "observation.images.image2": torch.stack([r[2] for r in batch_rows]), "observation.state": torch.stack([r[3] for r in batch_rows]), "task": [r[4] for r in batch_rows]}
    c = prefix_pool(B).numpy().astype(np.float16)
    for (i, *_), ci in zip(batch_rows, c): feats[i] = ci
    batch_rows.clear()
import time; t0 = time.time()
for n, i in enumerate(order):
    ep = int(T["episode"][i]); s = int(T["start"][i])
    if ep not in cache:
        cache.clear(); d = pq.read_table(files[ep], columns=["image", "wrist_image", "state"]).to_pandas(); cache[ep] = d
    d = cache[ep]; row = d.iloc[s]
    img = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")); wr = np.asarray(Image.open(io.BytesIO(row["wrist_image"]["bytes"])).convert("RGB"))
    batch_rows.append((i, to_t(img), to_t(wr), torch.tensor(np.asarray(row["state"], np.float32)), tasks[int(T["task"][i])]))
    if len(batch_rows) >= BS: flush()
    if n % 1000 == 0: print(f"{n}/{len(order)}  {time.time()-t0:.0f}s", flush=True)
flush(); np.savez(os.path.join(RD, f"pi05_prefix{PTAG}.npz"), c=feats); print("DONE pi05_features", feats.shape, "image size", img.shape, flush=True)
