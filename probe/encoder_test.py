"""Encoder sensitivity test. For several frozen encoders, on LIBERO task 0 frames (third-person camera):
  shift1 / shift2 : |f(x shifted by 1 or 2 px) - f(x)|  divided by  |f(next real frame) - f(x)|   (median over frames)
  same            : |f(x) - f(x)|  (determinism sanity, must be 0)
  bend_g1         : median per-frame turning angle of the per-frame vector path over 10 demos (no smoothing)
  floor           : speed at end-effector pause frames / 90th-percentile speed, per demo, median   (0 = ideal)
  ang_shift_next  : angle between the 1px-shift displacement and the next-frame displacement (90 = unrelated)
Shifts are applied at the encoder's own input resolution (after resize), with edge replication.
"""
import os, io, json, time, traceback
import numpy as np, torch, pyarrow.parquet as pq
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); TASK = 0; N_DEMOS = 10; N_SHIFT = 240
OUT = os.path.join(ROOT, "encoders"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(ROOT, "data", "libero_task"); rng = np.random.default_rng(0)
from huggingface_hub import hf_hub_download
REPO = "physical-intelligence/libero"
for f in ["meta/tasks.jsonl", "meta/episodes.jsonl"]: hf_hub_download(REPO, f, repo_type="dataset", local_dir=DATA)
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(DATA, "meta/tasks.jsonl"))}
episodes = [json.loads(l) for l in open(os.path.join(DATA, "meta/episodes.jsonl"))]
eps_idx = [e["episode_index"] for e in episodes if e["tasks"][0] == tasks[TASK]][:N_DEMOS]
demos = []
for ei in eps_idx:
    f = hf_hub_download(REPO, f"data/chunk-{ei // 1000:03d}/episode_{ei:06d}.parquet", repo_type="dataset", local_dir=DATA)
    d = pq.read_table(f).to_pandas()
    demos.append(dict(ep=ei, img=np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB")) for c in d["image"].tolist()]),
                      state=np.stack(d["state"].to_numpy()).astype(np.float32)))
print("demos", [(d["ep"], len(d["img"])) for d in demos], flush=True)
# frames for the shift test: random (demo, t) with t+1 valid
pairs = [(i, int(t)) for i in range(len(demos)) for t in rng.choice(len(demos[i]["img"]) - 1, size=N_SHIFT // len(demos), replace=False)]

def pause_frames(d):
    eef = d["state"][:, :3]; sp = np.linalg.norm(np.diff(eef, axis=0), axis=1); thr = np.percentile(sp, 25)
    return [t for t in range(2, len(sp) - 2) if sp[t] < thr and sp[t] <= sp[t-1] and sp[t] <= sp[t+1] and sp[t] < sp[t-2] and sp[t] < sp[t+2]]

def shift(x, k):  # x: (B,3,H,W) float tensor; shift right and down by k px with edge replication
    if k == 0: return x
    x = torch.nn.functional.pad(x, (k, 0, k, 0), mode="replicate")
    return x[:, :, :-k, :-k]

class Enc:
    """generic frozen image encoder: name, input size, mean/std, forward(pixel tensor)->(B,D)"""
    def __init__(self, name, size, mean, std, fwd): self.name, self.size, self.fwd = name, size, fwd; self.mean = torch.tensor(mean).view(1, 3, 1, 1).cuda(); self.std = torch.tensor(std).view(1, 3, 1, 1).cuda()
    def prep(self, imgs):  # uint8 (B,256,256,3) -> float (B,3,S,S) in [0,1], on GPU, NOT normalised yet (shift happens before normalisation)
        x = torch.from_numpy(np.stack([np.asarray(Image.fromarray(im).resize((self.size, self.size), Image.BICUBIC)) for im in imgs])).permute(0, 3, 1, 2).float().cuda() / 255.0
        return x
    @torch.no_grad()
    def embed(self, x, bs=32):
        out = []
        for i in range(0, len(x), bs):
            xb = (x[i:i + bs] - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.bfloat16): o = self.fwd(xb)
            if not torch.is_tensor(o): o = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.image_embeds
            out.append(o.float().cpu())
        return torch.cat(out).numpy()

IMN = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]); HALF = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]); CLIPN = ([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])
from transformers import AutoModel, CLIPModel, AutoModelForImageClassification
def build():
    encs = []
    def add(name, size, norm, loader):
        try:
            t0 = time.time(); fwd = loader(); encs.append(Enc(name, size, norm[0], norm[1], fwd)); print(f"loaded {name} ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e: print(f"SKIP {name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
    def dino(mid):
        m = AutoModel.from_pretrained(mid).eval().cuda(); return lambda x: m(pixel_values=x).last_hidden_state[:, 0]
    add("dinov2_b14_224", 224, IMN, lambda: dino("facebook/dinov2-base"))
    add("dinov2_b14_448", 448, IMN, lambda: dino("facebook/dinov2-base"))
    add("dinov2_reg_b14_224", 224, IMN, lambda: dino("facebook/dinov2-with-registers-base"))
    add("dinov3_b16_224", 224, IMN, lambda: dino("facebook/dinov3-vitb16-pretrain-lvd1689m"))
    def dinov3_timm(name):
        import timm
        m = timm.create_model(name, pretrained=True, num_classes=0).eval().cuda()   # num_classes=0 -> pooled (CLS) features
        return lambda x: m(x)
    add("dinov3_b16_224_timm", 224, IMN, lambda: dinov3_timm("vit_base_patch16_dinov3.lvd1689m"))
    add("dinov3_l16_224_timm", 224, IMN, lambda: dinov3_timm("vit_large_patch16_dinov3.lvd1689m"))
    def siglip():
        m = AutoModel.from_pretrained("google/siglip2-base-patch16-224").eval().cuda(); return lambda x: m.get_image_features(pixel_values=x)
    add("siglip2_b16_224", 224, HALF, siglip)
    def clip():
        m = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval().cuda(); return lambda x: m.get_image_features(pixel_values=x)
    add("clip_b16_224", 224, CLIPN, clip)
    def convnext():
        m = AutoModel.from_pretrained("facebook/convnext-base-224-22k").eval().cuda(); return lambda x: m(pixel_values=x).pooler_output
    add("convnext_b_224", 224, IMN, convnext)
    def resnet():
        m = AutoModel.from_pretrained("microsoft/resnet-50").eval().cuda(); return lambda x: m(pixel_values=x).pooler_output.flatten(1)
    add("resnet50_224", 224, IMN, resnet)
    return encs
encs = build()

# V-JEPA 2 (video): per-frame vector = mean over the spatial tokens of that frame's temporal slot, from 16-frame clips
vjepa = None
try:
    vjepa = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256").eval().cuda(); print("loaded vjepa2_vitl_256", flush=True)
except Exception as e: print("SKIP vjepa2:", type(e).__name__, str(e)[:160], flush=True)
@torch.no_grad()
def vjepa_slots(imgs, k=0):  # imgs uint8 (T,256,256,3) -> (ceil(T/2), D): one vector per 2-frame slot (tubelet 2), clips of 16 frames
    T = len(imgs); out = []; mean = torch.tensor(IMN[0]).view(1, 1, 3, 1, 1).cuda(); std = torch.tensor(IMN[1]).view(1, 1, 3, 1, 1).cuda()
    for s in range(0, T, 16):
        idx = list(range(s, min(s + 16, T))); pad = idx + [idx[-1]] * (16 - len(idx))
        x = torch.from_numpy(imgs[pad]).permute(0, 3, 1, 2).float().cuda() / 255.0
        x = ((shift(x, k)[None]) - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16): h = vjepa.get_vision_features(pixel_values_videos=x).float()
        h = h.reshape(1, 8, -1, h.shape[-1]).mean(2)[0].cpu().numpy()
        out.append(h[: (len(idx) + 1) // 2])
    return np.concatenate(out)

# ------------------------------------------------------------------ run
res = {}
def geometry_stats(vecs_per_demo):
    bends, floors = [], []
    for d, h in zip(demos, vecs_per_demo):
        dl = np.diff(h, axis=0); sp = np.linalg.norm(dl, axis=1)
        a, b = dl[:-1], dl[1:]; c = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        bends.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        pf = [t for t in pause_frames(d) if t < len(sp)]
        if pf: floors.append(np.median(sp[pf]) / (np.percentile(sp, 90) + 1e-12))
    return float(np.median(np.concatenate(bends))), float(np.median(floors))
for e in encs:
    try:
        t0 = time.time()
        # shift test
        xs = e.prep(np.stack([demos[i]["img"][t] for i, t in pairs])); xn = e.prep(np.stack([demos[i]["img"][t + 1] for i, t in pairs]))
        f0 = e.embed(xs); f0b = e.embed(xs); f1 = e.embed(shift(xs, 1)); f2 = e.embed(shift(xs, 2)); fn = e.embed(xn)
        dn = np.linalg.norm(fn - f0, axis=1); d1 = np.linalg.norm(f1 - f0, axis=1); d2 = np.linalg.norm(f2 - f0, axis=1); d0 = np.linalg.norm(f0b - f0, axis=1)
        ang = np.degrees(np.arccos(np.clip(np.einsum("td,td->t", f1 - f0, fn - f0) / (d1 * dn + 1e-12), -1, 1)))
        # path geometry on the demos
        vecs = [e.embed(e.prep(d["img"])) for d in demos]
        bend, floor = geometry_stats(vecs)
        res[e.name] = dict(dim=int(f0.shape[1]), same=float(np.median(d0)), shift1_over_next=float(np.median(d1 / dn)), shift2_over_next=float(np.median(d2 / dn)),
                           ang_shift_next=float(np.median(ang)), bend_g1=bend, floor=floor, next_norm=float(np.median(dn)))
        r = res[e.name]; print(f"{e.name:20s} D={r['dim']:5d}  same {r['same']:.1e}  shift1/next {r['shift1_over_next']:.2f}  shift2/next {r['shift2_over_next']:.2f}  "
                               f"ang(shift,next) {r['ang_shift_next']:.0f}  bend_g1 {r['bend_g1']:.0f}  floor {r['floor']:.2f}   {time.time()-t0:.0f}s", flush=True)
    except Exception: print("FAILED", e.name); traceback.print_exc()
if vjepa is not None:
    try:
        t0 = time.time()
        bends, floors = [], []
        for d in demos:
            h = vjepa_slots(d["img"]); dl = np.diff(h, axis=0); sp = np.linalg.norm(dl, axis=1)
            a, b = dl[:-1], dl[1:]; c = np.einsum("td,td->t", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            bends.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
            pf = sorted({t // 2 for t in pause_frames(d) if t // 2 < len(sp)})
            if pf: floors.append(np.median(sp[pf]) / (np.percentile(sp, 90) + 1e-12))
        d = demos[0]; f0 = vjepa_slots(d["img"][:64]); f1 = vjepa_slots(d["img"][:64], 1); f2 = vjepa_slots(d["img"][:64], 2)
        dn = np.linalg.norm(f0[1:] - f0[:-1], axis=1); d1 = np.linalg.norm(f1 - f0, axis=1)[:-1]; d2 = np.linalg.norm(f2 - f0, axis=1)[:-1]
        ang = np.degrees(np.arccos(np.clip(np.einsum("td,td->t", (f1 - f0)[:-1], f0[1:] - f0[:-1]) / (d1 * dn + 1e-12), -1, 1)))
        res["vjepa2_vitl_256 (2-frame slots)"] = dict(dim=1024, same=0.0, shift1_over_next=float(np.median(d1 / dn)), shift2_over_next=float(np.median(d2 / dn)), ang_shift_next=float(np.median(ang)),
                                     bend_g1=float(np.median(np.concatenate(bends))), floor=float(np.median(floors)), next_norm=float(np.median(dn)), note="per-slot vectors, step = 2 frames")
        r = res["vjepa2_vitl_256 (2-frame slots)"]; print(f"{'vjepa2 (2-frame slots)':20s} D=1024  shift1/next {r['shift1_over_next']:.2f}  shift2/next {r['shift2_over_next']:.2f}  ang {r['ang_shift_next']:.0f}  bend {r['bend_g1']:.0f}  floor {r['floor']:.2f}   {time.time()-t0:.0f}s", flush=True)
    except Exception: print("FAILED vjepa2"); traceback.print_exc()
# pixels controls: full 256 and downsampled 32x32 (shift applied at 256, then downsampled)
def px(imgs, k=0, size=256):
    x = imgs.astype(np.float32) / 255.0
    if k: x = np.pad(x, ((0, 0), (k, 0), (k, 0), (0, 0)), mode="edge")[:, :-k, :-k]
    if size != 256: x = np.stack([np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) for im in x]).astype(np.float32) / 255.0
    return x.reshape(len(x), -1)
for size in [256, 32]:
    vecs = [px(d["img"], 0, size) for d in demos]; bend, floor = geometry_stats(vecs)
    X = np.stack([demos[i]["img"][t] for i, t in pairs]); XN = np.stack([demos[i]["img"][t + 1] for i, t in pairs])
    f0, fn, f1, f2 = px(X, 0, size), px(XN, 0, size), px(X, 1, size), px(X, 2, size)
    dn = np.linalg.norm(fn - f0, axis=1); d1 = np.linalg.norm(f1 - f0, axis=1); d2 = np.linalg.norm(f2 - f0, axis=1)
    ang = np.degrees(np.arccos(np.clip(np.einsum("td,td->t", f1 - f0, fn - f0) / (d1 * dn + 1e-12), -1, 1)))
    res[f"pixels_{size}"] = dict(dim=size * size * 3, same=0.0, shift1_over_next=float(np.median(d1 / dn)), shift2_over_next=float(np.median(d2 / dn)), ang_shift_next=float(np.median(ang)), bend_g1=bend, floor=floor, next_norm=float(np.median(dn)))
    r = res[f"pixels_{size}"]; print(f"{'pixels_'+str(size):20s} shift1/next {r['shift1_over_next']:.2f}  shift2/next {r['shift2_over_next']:.2f}  ang {r['ang_shift_next']:.0f}  bend_g1 {bend:.0f}  floor {floor:.2f}", flush=True)
json.dump(res, open(os.path.join(OUT, "encoder_test.json"), "w"), indent=1)

names = list(res); fig, ax = plt.subplots(1, 3, figsize=(16, 5))
y = np.arange(len(names))
ax[0].barh(y - 0.2, [res[n]["shift1_over_next"] for n in names], 0.4, color="#1b2230", label="1 px shift"); ax[0].barh(y + 0.2, [res[n]["shift2_over_next"] for n in names], 0.4, color="#b0b7c3", label="2 px shift")
ax[0].axvline(1, color="#e34948", lw=1, ls="--"); ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=8); ax[0].set_title("vector change from a pixel shift ÷ change to the next real frame", fontsize=9); ax[0].legend(fontsize=8)
ax[1].barh(y, [res[n]["bend_g1"] for n in names], color="#1b2230"); ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_title("median per-frame bend (deg), 10 demos", fontsize=9)
ax[2].barh(y, [res[n]["floor"] for n in names], color="#1b2230"); ax[2].set_yticks(y); ax[2].set_yticklabels([]); ax[2].set_title("speed at arm pauses ÷ 90th-pct speed (0 = ideal)", fontsize=9)
for a in ax: a.grid(axis="x", color="#e6e6e6"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "encoder_test.png"), dpi=120)
with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
    f.write("# Encoder sensitivity test, LIBERO task 0, third-person camera, 10 demos, 240 shift frames\n\n| encoder | dim | same-frame | 1px shift / next | 2px shift / next | angle(shift, next) | median bend g1 | pause floor |\n|---|---|---|---|---|---|---|---|\n")
    for n in names:
        r = res[n]; f.write(f"| {n} | {r['dim']} | {r['same']:.0e} | {r['shift1_over_next']:.2f} | {r['shift2_over_next']:.2f} | {r['ang_shift_next']:.0f} | {r['bend_g1']:.0f}° | {r['floor']:.2f} |\n")
    f.write("\n'1px shift / next' = how far the vector moves when the image is shifted one pixel, as a fraction of how far it moves to the next real frame (median). 1.0 = a one-pixel shift is as big as a real frame of motion.\n")
print("DONE", flush=True)
