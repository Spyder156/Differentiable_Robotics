"""Encoder v1: a frame encoder whose output moves smoothly and faithfully with the world.

Backbone: frozen DINOv2-B with LoRA on attention q/k/v. Heads: CLS -> MLP -> 256; 4x4 pooled patch grid -> Linear -> 16x128.
Output h = [cls256 ; grid(16x128)] = 2304 numbers per frame. A frozen DINOv2-B copy gives the anchor target
f = [cls768 ; grid(16x768)] = 13056 numbers.

Training sample: a triplet of frames from one demo at t, t+a, t+2a (a in 1..4), third-person camera at 224x224.
Losses (all scale-free):
  anchor     |W h - f|^2 / |f|^2                                    keeps DINO's content, prevents collapse
  straight   cauchy( |d2 - d1| / (|d1| + |d2|) ),  d1 = h2-h1, d2 = h3-h2   second difference; Cauchy (log) so real corners survive
  still      ( |h(x1 shifted 1px) - h1| / mean|d1| )^2                a pixel shift is not motion
  pace       ( log|d1| - log|d2| - (log m1 - log m2) )^2            step size follows how far the end-effector (and fingers) moved
Training only uses images as input; the end-effector displacement m is a target, never an input.
Held out: LIBERO-10 (task_index 0-9). Metrics on held-out demos every EVAL_EVERY steps: per-frame bend, pause floor,
1px-shift ratio, for the trained encoder and for frozen DINO.
"""
import os, json, glob, time, math, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok")
STEPS = int(os.environ.get("STEPS", 10000)); BS = int(os.environ.get("BS", 16)); LR = float(os.environ.get("LR", 1e-4))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 1000)); HELD = set(range(10)); MAXA = 4
W_ANC, W_STR, W_STILL, W_PACE = [float(x) for x in os.environ.get("WEIGHTS", "1,1,1,0.5").split(",")]
MODE = os.environ.get("MODE", "full")        # full: fine-tune the whole backbone; lora: LoRA on q/k/v only
ANCHOR = os.environ.get("ANCHOR", "cos")     # cos: keep DINO's direction (meaning) only; mse: reproduce its numbers (forces the residue too); ccos: cosine on batch-centered features (no free mean solution)
W_VAR = float(os.environ.get("W_VAR", "0"))   # VICReg-style variance (std >= 1 per dim) + covariance (off-diagonal -> 0) term on h, prevents folding into a few dims
STILL_NORM = os.environ.get("STILL_NORM", "mean")   # mean | median: which batch statistic of |d1| normalises the still-scene loss
PACE = os.environ.get("PACE", "state")   # state: pace target = end-effector + finger displacement (robot state, v1a/v1b); pixel: IMAGE-ONLY target = mean |gray32(x_{t+a}) - gray32(x_t)| (v1c; nothing about the arm pose enters)
LR_BB = float(os.environ.get("LR_BB", 2e-5)); RUN = os.environ.get("RUN", "encoder_v1")
OUT = os.path.join(ROOT, RUN); os.makedirs(OUT, exist_ok=True)
DELTA = 0.3; EPS = 1e-6; EPS_M = 1e-4 if os.environ.get("PACE", "state") == "state" else 1e-3   # pixel: a still 32x32 frame still differs by ~1e-3 (sensor/render noise)
# Optional paired objective study. The ordinary training entry point retains its original sampler.
paired_study = os.environ.get("AKTOK_PAIRED_CAMERA")
paired_arm = os.environ.get("AKTOK_CAMERA_ARM")
if paired_study and paired_arm not in ("ordered", "static"):
    raise ValueError("Choose an ordered or static paired-camera arm.")
torch.manual_seed(0); np.random.seed(0)
dev = "cuda"

# ------------------------------------------------------------------ data: one memmap for all frames
FR = os.path.join(ROOT, "frames224"); MM = os.path.join(FR, "all_img.npy"); IDX = os.path.join(FR, "index.json")
if not os.path.exists(IDX):
    files = sorted(glob.glob(os.path.join(FR, "episode_*.npz"))); index = []; N = 0
    for f in files:
        z = np.load(f); index.append(dict(ep=int(z["episode_index"]), task=int(z["task_index"]), start=N, T=len(z["img"]))); N += len(z["img"])
    img = np.lib.format.open_memmap(MM, mode="w+", dtype=np.uint8, shape=(N, 224, 224, 3)); st = np.zeros((N, 8), np.float32)
    for f, e in zip(files, index):
        z = np.load(f); img[e["start"]:e["start"] + e["T"]] = z["img"]; st[e["start"]:e["start"] + e["T"]] = z["state"]
    img.flush(); np.save(os.path.join(FR, "all_state.npy"), st); json.dump(index, open(IDX, "w"))
    print(f"memmap built: {N} frames, {len(index)} episodes", flush=True)
index = json.load(open(IDX)); STATE = np.load(os.path.join(FR, "all_state.npy"))
train_eps = [e for e in index if e["task"] not in HELD]; held_eps = [e for e in index if e["task"] in HELD]
print(f"train episodes {len(train_eps)} ({sum(e['T'] for e in train_eps)} frames), held-out {len(held_eps)}", flush=True)

def motion(s1, s2):  # how far the world moved between two states: end-effector xyz (m) + finger opening change (m-ish)
    return float(np.linalg.norm(s2[:3] - s1[:3]) + abs(s2[6] - s1[6]))

class Triplets(Dataset):
    def __init__(self, eps, n):
        self.eps, self.n = eps, n
        self.img = None
        self.schedule = np.load(os.path.join(paired_study, "triplets.npy"), mmap_mode="r") if paired_study else None
        if self.schedule is not None:
            assert self.schedule.shape == (n, 3)
    def __len__(self): return self.n
    def __getitem__(self, i):
        if self.img is None: self.img = np.load(MM, mmap_mode="r")
        if self.schedule is None:
            rng = np.random.default_rng(i * 7919 + int(time.time() * 1e6) % 100000)
            e = self.eps[rng.integers(len(self.eps))]; a = int(rng.integers(1, MAXA + 1)); t = int(rng.integers(0, e["T"] - 2 * a))
            ids = [e["start"] + t, e["start"] + t + a, e["start"] + t + 2 * a]
        else:
            ids = self.schedule[i]
        x = np.stack([self.img[j] for j in ids]); s = STATE[ids]
        return torch.from_numpy(x), torch.tensor([motion(s[0], s[1]), motion(s[1], s[2])], dtype=torch.float32)

# ------------------------------------------------------------------ model
from transformers import Dinov2Model
from peft import LoraConfig, get_peft_model
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def to_input(x_uint8):  # (B,224,224,3) uint8 -> normalised float (B,3,224,224)
    return ((x_uint8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0) - MEAN) / STD
def shift1(x):  # 1 px right/down, replicate edge
    return F.pad(x, (1, 0, 1, 0), mode="replicate")[:, :, :-1, :-1]
def pool_grid(tokens):  # (B,256,768) patch tokens -> (B,16,768) 4x4 average pool
    B = tokens.shape[0]; g = tokens.reshape(B, 16, 16, -1).permute(0, 3, 1, 2); return F.adaptive_avg_pool2d(g, 4).permute(0, 2, 3, 1).reshape(B, 16, -1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        base = Dinov2Model.from_pretrained("facebook/dinov2-base")
        base.gradient_checkpointing_enable()
        if MODE == "lora":
            self.backbone = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj"]))
        else:
            self.backbone = base   # every parameter trainable, including the patch embedding
        self.head_cls = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 256))
        self.head_grid = nn.Linear(768, 128)
    def forward(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state
        return torch.cat([self.head_cls(h[:, 0]), self.head_grid(pool_grid(h[:, 1:])).flatten(1)], dim=1)   # (B, 2304)
class Frozen(nn.Module):
    def __init__(self):
        super().__init__(); self.m = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
        for p in self.m.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def forward(self, x):
        h = self.m(pixel_values=x).last_hidden_state; return torch.cat([h[:, 0], pool_grid(h[:, 1:]).flatten(1)], dim=1)   # (B, 13056)
enc = Encoder().to(dev); frozen = Frozen().to(dev); anchor = nn.Linear(2304, 13056).to(dev)
bb_params = [p for p in enc.backbone.parameters() if p.requires_grad]
head_params = list(enc.head_cls.parameters()) + list(enc.head_grid.parameters()) + list(anchor.parameters())
params = bb_params + head_params
if paired_study:
    import hashlib
    initial_digest = hashlib.sha256()
    for parameter in params:
        initial_digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    with open(os.path.join(paired_study, paired_arm + "_initial.sha256"), "w") as handle:
        handle.write(initial_digest.hexdigest() + "\n")
    scale_file = os.path.join(paired_study, "ordered_shift_scale.npy")
    shift_scale = np.load(scale_file) if paired_arm == "static" else np.empty(STEPS, "f")
    assert shift_scale.shape == (STEPS,)
print(f"mode {MODE} anchor {ANCHOR}: trainable params backbone {sum(p.numel() for p in bb_params)/1e6:.1f}M (lr {LR_BB:.0e}) heads {sum(p.numel() for p in head_params)/1e6:.1f}M (lr {LR:.0e})", flush=True)
opt = torch.optim.AdamW([dict(params=bb_params, lr=LR_BB), dict(params=head_params, lr=LR)], weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
def cauchy(r): return torch.log1p((r / DELTA) ** 2)

# ------------------------------------------------------------------ metrics on held-out demos
@torch.no_grad()
def embed_episode(model, e, bs=64):
    img = np.load(MM, mmap_mode="r"); out = []
    for i in range(e["start"], e["start"] + e["T"], bs):
        x = to_input(torch.from_numpy(np.ascontiguousarray(img[i:min(i + bs, e["start"] + e["T"])])))
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x).float().cpu())
    return torch.cat(out).numpy()
def pause_frames(s):
    sp = np.linalg.norm(np.diff(s[:, :3], axis=0), axis=1); thr = np.percentile(sp, 25)
    return [t for t in range(2, len(sp) - 2) if sp[t] < thr and sp[t] <= sp[t-1] and sp[t] <= sp[t+1] and sp[t] < sp[t-2] and sp[t] < sp[t+2]]
@torch.no_grad()
def metrics(model, eps):
    bends, floors, ratios = [], [], []
    img = np.load(MM, mmap_mode="r")
    for e in eps:
        h = embed_episode(model, e); s = STATE[e["start"]:e["start"] + e["T"]]
        d = np.diff(h, axis=0); sp = np.linalg.norm(d, axis=1); a, b = d[:-1], d[1:]
        c = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12); bends.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        pf = [t for t in pause_frames(s) if t < len(sp)]
        if pf: floors.append(np.median(sp[pf]) / (np.percentile(sp, 90) + 1e-12))
        ids = np.arange(e["start"], e["start"] + e["T"] - 1, max(1, e["T"] // 20))[:20]
        x = to_input(torch.from_numpy(np.ascontiguousarray(img[ids]))); xn = to_input(torch.from_numpy(np.ascontiguousarray(img[ids + 1])))
        with torch.autocast("cuda", dtype=torch.bfloat16): f0, f1, fn = model(x).float(), model(shift1(x)).float(), model(xn).float()
        ratios.append(((f1 - f0).norm(dim=1) / ((fn - f0).norm(dim=1) + 1e-9)).median().item())
    return dict(bend=float(np.median(np.concatenate(bends))), floor=float(np.median(floors)), shift_ratio=float(np.median(ratios)))

eval_eps = held_eps[::max(1, len(held_eps) // 10)][:10]
if paired_study:
    log = []
else:
    enc.eval(); m0 = metrics(frozen, eval_eps); print("frozen DINO (cls+grid) on held-out:", m0, flush=True)
    m_init = metrics(enc, eval_eps); print("encoder at init:", m_init, flush=True)
    log = [dict(step=0, frozen=m0, enc=m_init)]

# ------------------------------------------------------------------ train
dl = DataLoader(Triplets(train_eps, STEPS * BS), batch_size=BS, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
enc.train(); t0 = time.time(); run = {}
for step, (x, m) in enumerate(dl, 1):
    B = x.shape[0]; xs = to_input(x.reshape(-1, 224, 224, 3))                      # (3B,3,224,224) ordered [b0t1,b0t2,b0t3,b1t1,...]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = enc(torch.cat([xs, shift1(xs[0::3])])).float()                          # (3B + B, 2304)
        f = frozen(xs).float()
    h3, hs = h[:3 * B].reshape(B, 3, -1), h[3 * B:]
    h1, h2, hh3 = h3[:, 0], h3[:, 1], h3[:, 2]; d1, d2 = h2 - h1, hh3 - h2
    n1, n2 = d1.norm(dim=1), d2.norm(dim=1)
    L_str = cauchy((d2 - d1).norm(dim=1) / (n1 + n2 + EPS)).mean()
    nref = n1.detach().median() if STILL_NORM == "median" else n1.detach().mean()
    if paired_study:
        if paired_arm == "ordered":
            shift_scale[step - 1] = float(nref)
        else:
            nref = h1.new_tensor(shift_scale[step - 1])
    L_still = ((hs - h1).norm(dim=1) / (nref + EPS)).pow(2).mean()
    m = m.to(dev)
    if PACE == "pixel":   # image-only pace target: how much the 32x32 grey image changed between the frames of the triplet, in [0,1] units
        g = F.avg_pool2d(xs.mul(STD).add(MEAN).mean(1, keepdim=True), 7).reshape(B, 3, -1)           # (B,3,1024) grey at 32x32
        m = torch.stack([(g[:, 1] - g[:, 0]).abs().mean(1), (g[:, 2] - g[:, 1]).abs().mean(1)], 1)
    L_pace = ((torch.log(n1 + EPS) - torch.log(n2 + EPS)) - (torch.log(m[:, 0] + EPS_M) - torch.log(m[:, 1] + EPS_M))).pow(2).mean()
    if ANCHOR == "cos": L_anc = (1 - F.cosine_similarity(anchor(h[:3 * B]), f, dim=1)).mean()
    elif ANCHOR == "ccos":
        wh = anchor(h[:3 * B]); L_anc = (1 - F.cosine_similarity(wh - wh.mean(0, keepdim=True), f - f.mean(0, keepdim=True), dim=1)).mean()
    else: L_anc = ((anchor(h[:3 * B]) - f).pow(2).sum(1) / (f.pow(2).sum(1) + EPS)).mean()
    if W_VAR > 0:
        hb = h[:3 * B]; hc = hb - hb.mean(0, keepdim=True); std = torch.sqrt(hc.var(0) + 1e-4)
        L_var = F.relu(1 - std).mean()
        cov = (hc.T @ hc) / (hc.shape[0] - 1); L_cov = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / hc.shape[1]
        L_vc = L_var + 0.04 * L_cov
    else: L_vc = torch.zeros((), device=dev)
    loss = W_ANC * L_anc + W_STR * L_str + W_STILL * L_still + W_PACE * L_pace + W_VAR * L_vc
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    for k, v in dict(loss=loss, anc=L_anc, str=L_str, still=L_still, pace=L_pace, vc=L_vc).items(): run[k] = run.get(k, 0) + v.item()
    if step % 50 == 0:
        print(f"step {step}  " + "  ".join(f"{k} {v/50:.3f}" for k, v in run.items()) + f"  lr {sched.get_last_lr()[0]:.1e}  {time.time()-t0:.0f}s", flush=True); run = {}
    if step % EVAL_EVERY == 0 or step == STEPS:
        enc.eval(); me = {} if paired_study else metrics(enc, eval_eps); enc.train()
        if not paired_study:
            print(f"EVAL step {step}: encoder {me}   frozen {m0}", flush=True)
        log.append(dict(step=step, enc=me))
        json.dump(log, open(os.path.join(OUT, "metrics_log.json"), "w"), indent=1)
        torch.save(dict(mode=MODE, backbone=enc.backbone.state_dict(), head_cls=enc.head_cls.state_dict(), head_grid=enc.head_grid.state_dict(), anchor=anchor.state_dict(), step=step),
                   os.path.join(OUT, f"{RUN}_step{step}.pt"))
    if step >= STEPS: break
if paired_study and paired_arm == "ordered":
    np.save(scale_file, shift_scale)
print("DONE training", flush=True)
