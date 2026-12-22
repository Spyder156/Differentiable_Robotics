"""Closed loop with pi0.5's backbone as the planner and our action side as the executor.
  move start: pi0.5 prefix on the current observation (both cameras, state, sentence) -> head -> Delta_hat, n_hat; z_end_hat = z_s + Delta_hat
  every frame: DINO -> EMA -> our language-aware causal surface -> z_t; a_t = G(z_t, z_end_hat - z_t); the move ends on arrival or at
  TIME_FACTOR x n_hat. Same harness, same episodes as pi05_eval.py and sim_eval.py.
env: RUN (our stack), SUITES, N_INIT, TASKS, PORT, OUT_TAG, ARRIVE, MAX_CHUNK, MIN_CHUNK, TIME_FACTOR."""
import os, sys, json, time, math, re, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/workspace/encoder"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from transformers import Dinov2Model
from sim_client import Sim
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
ROOT = "/workspace/aktok"; RUN = os.environ.get("RUN", "tok7_lang_turns_p005"); RD = os.path.join(ROOT, "tokenizer5", RUN); log = json.load(open(os.path.join(RD, "log.json"))); cfg = log["cfg"]
for k, v in [("CUTS", cfg["cuts"]), ("SEG_LEN", cfg["seg_len"]), ("DECODER", cfg["decoder"]), ("DEC_LAYERS", cfg["dec_layers"]), ("ALPHA", cfg["alpha"]), ("RUN", RUN), ("USE_LANG", cfg.get("lang", 0)), ("TASK_EMB", cfg.get("task_emb", 1))]: os.environ[k] = str(v)
import tokenizer_train5 as T5
dev = torch.device("cuda"); D = T5.D; SUITES = os.environ.get("SUITES", "spatial,object,goal").split(","); N_INIT = int(os.environ.get("N_INIT", "10")); PORT = int(os.environ.get("PORT", "5711"))
ARRIVE = float(os.environ.get("ARRIVE", "0.25")); MAX_CHUNK = int(os.environ.get("MAX_CHUNK", "60")); MIN_CHUNK = int(os.environ.get("MIN_CHUNK", "3")); TIME_FACTOR = float(os.environ.get("TIME_FACTOR", "1.3"))
TAG = os.environ.get("OUT_TAG", "hybrid"); TASKS = os.environ.get("TASKS", "all"); OUT = "/workspace/pi/sim_eval"; os.makedirs(OUT, exist_ok=True)
RECORD = int(os.environ.get("RECORD", "0")); REC_DIR = os.path.join(OUT, "rec_" + TAG); os.makedirs(REC_DIR, exist_ok=True) if RECORD else None   # RECORD=1: save every frame of init 0 of each task (both cameras, state, z_t, destination, chunk ids, actions) for Rerun
# ---- our executor
nz = np.load(os.path.join(RD, "norm.npz")); x_mean, x_std, a_mean, a_std = [torch.from_numpy(nz[k]).to(dev) for k in ["x_mean", "x_std", "a_mean", "a_std"]]
surf = T5.Surface().to(dev).eval(); dec = T5.DestDecoder().to(dev).eval(); surf.load_state_dict(torch.load(os.path.join(RD, "model.pt"), map_location=dev)["surf"]); dec.load_state_dict(torch.load(os.path.join(RD, "policy.pt"), map_location=dev)["dec"])
TEXT = np.load(os.path.join(ROOT, "text_clip.npz")); tasks_json = {re.sub(r"[^a-z0-9 ]", "", v.lower()).strip(): int(k) for k, v in json.load(open(os.path.join(ROOT, "tasks.json"))).items()}
def words_for(task): return dict(words=torch.from_numpy(TEXT["tokens"][[task]].astype(np.float32)).to(dev), wmask=torch.from_numpy(TEXT["mask"][[task]]).to(dev)) if cfg.get("lang") else {}
dino = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(dev); MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
@torch.no_grad()
def features(img256):
    x = torch.from_numpy(np.array(Image.fromarray(img256).resize((224, 224), Image.BICUBIC))).to(dev).permute(2, 0, 1)[None].float() / 255.0
    with torch.autocast("cuda", dtype=torch.bfloat16): h = dino(pixel_values=(x - MEAN) / STD).last_hidden_state.float()
    return torch.cat([h[0, 0], F.adaptive_avg_pool2d(h[:, 1:].reshape(1, 16, 16, 768).permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1).reshape(16 * 768)])
# ---- pi0.5 planner
POL = os.environ.get("POLICY", "lerobot/pi05_libero"); PTAG = os.environ.get("PTAG", ""); policy = PI05Policy.from_pretrained(POL).to(dev).eval(); pre, _ = make_pre_post_processors(policy.config, POL, preprocessor_overrides={"device_processor": {"device": str(dev)}}); model = policy.model
PLANNER = os.environ.get("PLANNER", "mlp")   # mlp: memoryless head on the current prefix; seq: causal transformer over the episode's moves so far
if PLANNER == "seq":
    import importlib.util; spec = importlib.util.spec_from_file_location("seqmod", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pi05_seq_model.py")); seqmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(seqmod)
    sk = torch.load(os.path.join(RD, f"pi05_seq{PTAG}.pt"), map_location=dev, weights_only=False); seq = seqmod.Seq().to(dev); seq.load_state_dict(sk["model"]); seq.eval(); s_mu, s_sd = torch.from_numpy(sk["c_mu"]).to(dev), torch.from_numpy(sk["c_sd"]).to(dev)
hk = torch.load(os.path.join(RD, f"pi05_head{PTAG}.pt"), map_location=dev, weights_only=False); USE_Z = int(hk["use_z"]); head = torch.nn.Sequential(torch.nn.Linear(2048 + (D if USE_Z else 0), 1024), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Linear(1024, D + 1)).to(dev); head.load_state_dict(hk["head"]); head.eval()
h_mu, h_sd = torch.from_numpy(hk["mu"]).to(dev), torch.from_numpy(hk["sd"]).to(dev)
def to_t(img): return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)[None]
@torch.no_grad()
def plan(r, zs, lang):
    b = pre({"observation.images.image": to_t(r["img"]), "observation.images.image2": to_t(r["wrist"]), "observation.state": torch.from_numpy(r["state"]).float()[None], "task": [lang]})
    images, img_masks = policy._preprocess_images(b); states, state_masks = policy._prepare_memory_states(b); tokens, masks = b["observation.language.tokens"], b["observation.language.attention_mask"]
    embs, pad_masks, att_masks = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks); att2d = make_att_2d_masks(pad_masks, att_masks); pos = torch.cumsum(pad_masks, dim=1) - 1
    att4d = model._prepare_attention_masks_4d(att2d, dtype=embs.dtype if model.use_typed_attention_masks else None); model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    (out, _), _ = model.paligemma_with_expert.forward(attention_mask=att4d, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=False)
    m = pad_masks.float()[..., None]; c = ((out.float() * m).sum(1) / m.sum(1))[0]
    if PLANNER == "seq":
        hist["c"].append((c - s_mu) / s_sd); hist["z"].append(zs); hist["dp"].append(hist["d"][-1] if hist["d"] else torch.zeros(D, device=dev))
        P = seq(torch.stack(hist["c"])[None], torch.stack(hist["z"])[None], torch.stack(hist["dp"])[None])[0, -1]; hist["d"].append(P[:D]); return P[:D], int(np.clip(round(math.exp(float(P[D]))), 1, MAX_CHUNK))
    x = torch.cat([c, zs]) if USE_Z else c; P = head(((x - h_mu) / h_sd)[None])[0]; return P[:D], int(np.clip(round(math.exp(float(P[D]))), 1, MAX_CHUNK))
sim = Sim(port=PORT, log=f"/workspace/sim/server_{PORT}.log"); results = []; t_all = time.time()
for suite in SUITES:
    tids = range(10) if TASKS == "all" else [int(x) for x in TASKS.split(",")]
    for tid in tids:
        succ = 0; lens_all = []; steps_all = []
        for init in range(N_INIT):
            r = sim.reset(suite, tid, init); task = tasks_json[re.sub(r"[^a-z0-9 ]", "", r["task"].lower()).strip()]; max_steps = r["max_steps"]; lang = r["task"]; X = []; hist = dict(c=[], z=[], dp=[], d=[]); rec = dict(img=[], wrist=[], state=[], z=[], zend=[], chunk=[], action=[], arrive=[]) if (RECORD and init == 0) else None; k_id = -1; ema = None; t = 0; done = False; success = False; chunk_lens = []; s = None
            if init == 0: print(f"[{suite} task {tid}] '{r['task']}' -> dataset task {task}", flush=True)
            with torch.no_grad():
                while t < max_steps and not done:
                    f = features(r["img"]); ema = f if ema is None else cfg["alpha"] * f + (1 - cfg["alpha"]) * ema; X.append((ema - x_mean) / x_std)
                    z = surf(torch.stack(X)[None], torch.ones(1, len(X), dtype=torch.bool, device=dev), **words_for(task))[0]; zt = z[-1]
                    if s is None: s = t; delta, n_hat = plan(r, zt, lang); zend = zt + delta; dmin = float(delta.norm()); D0 = dmin + 1e-6; k_id += 1
                    hq = z[s:][None]; a = dec(hq, zend[None], z[s][None], torch.zeros(1, len(hq[0]), dtype=torch.bool, device=dev))[0, -1]
                    d = float((zend - zt).norm()); dmin = min(dmin, d); L = t - s + 1
                    end = (L >= MIN_CHUNK and d < ARRIVE * D0) or (L >= 10 and d > dmin + ARRIVE * D0) or L >= TIME_FACTOR * n_hat or L >= MAX_CHUNK
                    act = (a * a_std + a_mean).cpu().numpy(); act[6] = 1.0 if act[6] > 0 else -1.0; act[:6] = np.clip(act[:6], -1, 1)
                    if rec is not None: rec["img"].append(r["img"]); rec["wrist"].append(r["wrist"]); rec["state"].append(r["state"]); rec["z"].append(zt.cpu().numpy()); rec["zend"].append(zend.cpu().numpy()); rec["chunk"].append(k_id); rec["action"].append(act.copy()); rec["arrive"].append(d / D0)
                    r = sim.step(act); t += 1; done = r["done"]; success = r["success"]
                    if end or done: chunk_lens.append(t - s); s = None
            if rec is not None: np.savez_compressed(os.path.join(REC_DIR, f"{suite}_t{tid}_init{init}.npz"), task=lang, success=success, steps=t, chunk_lens=np.array(chunk_lens), **{k: np.array(v) for k, v in rec.items()})
            succ += int(success); lens_all += chunk_lens; steps_all.append(t); print(f"[{suite} task {tid} init {init}] {'SUCCESS' if success else 'fail'} steps {t} chunks {len(chunk_lens)} mean len {np.mean(chunk_lens):.1f}  ({time.time()-t_all:.0f}s)", flush=True)
        results.append(dict(suite=suite, task=tid, task_index=task, n=N_INIT, success=succ / N_INIT, mean_steps=float(np.mean(steps_all)), mean_chunk_len=float(np.mean(lens_all)), chunk_lens=lens_all))
        json.dump(dict(run=RUN, planner=PLANNER, policy=POL, ptag=PTAG, arrive=ARRIVE, time_factor=TIME_FACTOR, results=results), open(os.path.join(OUT, f"{TAG}.json"), "w"), indent=1); print(f"== {suite} task {tid}: success {succ}/{N_INIT}", flush=True)
sim.close()
for suite in SUITES: rs = [x for x in results if x["suite"] == suite]; print(f"SUITE {suite}: success {np.mean([x['success'] for x in rs]):.3f} over {len(rs)} tasks x {N_INIT}", flush=True)
print("DONE hybrid_eval", flush=True)
