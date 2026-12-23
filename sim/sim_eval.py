"""Closed-loop LIBERO evaluation of a tokenizer_train5 run. Everything online and causal:
  frame (256, dataset orientation) -> resize 224 (bicubic, as prep_data) -> frozen DINOv2-B [cls ; 4x4 grid] (as export_frozen)
  -> EMA(alpha) -> normalise -> causal Surface over the history -> z_t
  token start: policy(task id, z_0, past (z_start, token)) -> token
  dest decoder: a_t = G(z_t, z_end_hat - z_t) every frame; chunk ends on arrival (turn cuts) or after SEG_LEN frames (fixed cuts)
  slot decoder: a_i = Head(Z_hat, phase(i)) for n_hat frames, open loop (nothing inside the chunk reads the camera)
env: RUN, SUITES (comma: spatial,object,goal), N_INIT, TASKS (comma or all), PORT, ARRIVE (0.25), MAX_CHUNK (80), OUT_TAG."""
import os, sys, json, time, math, re, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/workspace/encoder"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from transformers import Dinov2Model
from sim_client import Sim
ROOT = os.environ.get("AKTOK_ROOT", "/workspace/aktok"); RUN = os.environ["RUN"]; RD = next(d for d in [os.path.join(ROOT, "tokenizer5", RUN), os.path.join(ROOT, "tokenizer6", RUN)] if os.path.exists(os.path.join(d, "log.json"))); log = json.load(open(os.path.join(RD, "log.json"))); cfg = log["cfg"]
for k, v in [("CUTS", cfg["cuts"]), ("SEG_LEN", cfg["seg_len"]), ("DECODER", cfg["decoder"]), ("DEC_LAYERS", cfg["dec_layers"]), ("ALPHA", cfg["alpha"]), ("RUN", RUN), ("USE_LANG", cfg.get("lang", 0)), ("TASK_EMB", cfg.get("task_emb", 1))]: os.environ[k] = str(v)
import tokenizer_train5 as T5
dev = "cuda"; D = T5.D; SUITES = os.environ.get("SUITES", "spatial,object,goal").split(","); N_INIT = int(os.environ.get("N_INIT", "10")); PORT = int(os.environ.get("PORT", "5555"))
ARRIVE = float(os.environ.get("ARRIVE", "0.25")); MAX_CHUNK = int(os.environ.get("MAX_CHUNK", "80")); STALL = int(os.environ.get("STALL", "0")); MIN_CHUNK = int(os.environ.get("MIN_CHUNK", "3")); REFINE = int(os.environ.get("REFINE", "0"))
TAG = os.environ.get("OUT_TAG", RUN); TASKS = os.environ.get("TASKS", "all"); FORCE_SEG = int(os.environ.get("FORCE_SEG", "0")); FULLREC = int(os.environ.get("FULLREC", "0")); PROG = float(os.environ.get("PROG", "0")); TIME_FACTOR = float(os.environ.get("TIME_FACTOR", "0")); PERTURB = float(os.environ.get("PERTURB", "0"))
# FULLREC=1: record init 0 of every task in full (cameras, encoder features, mixed embeddings, destinations, moves, actions). PROG>0: progress rule D. TIME_FACTOR: rule E time budget.
# STALL>0: end the move when the distance to the destination has not improved for STALL frames. REFINE=k>0: re-predict the end of the move in progress every k frames (policy trained with POLICY=refine).
OUT = os.path.join(ROOT, "sim_eval"); os.makedirs(OUT, exist_ok=True); FR_DIR = os.path.join(OUT, "fullrec_" + TAG); os.makedirs(FR_DIR, exist_ok=True) if FULLREC else None
INIT_START = int(os.environ.get("INIT_START", 0))
PAIR_DIR = os.environ.get("GRIP_PAIRS")
if PAIR_DIR:
    os.makedirs(PAIR_DIR, exist_ok=True)
DESTINATION_TEST = os.environ.get("DESTINATION_TEST", "zero" if os.environ.get("ZERO_MOVE") == "1" else "normal")
assert DESTINATION_TEST in ("normal", "zero", "previous")
if DESTINATION_TEST != "normal":
    assert cfg["decoder"] == "dest" and cfg["cuts"] == "fixed" and not REFINE
TEXT = np.load(os.path.join(ROOT, "text_clip.npz")) if cfg.get("lang") else None
def words_for(task): return {} if TEXT is None else dict(words=torch.from_numpy(TEXT["tokens"][[task]].astype(np.float32)).to(dev), wmask=torch.from_numpy(TEXT["mask"][[task]]).to(dev))
nz = np.load(os.path.join(RD, "norm.npz")); x_mean, x_std, a_mean, a_std = [torch.from_numpy(nz[k]).to(dev) for k in ["x_mean", "x_std", "a_mean", "a_std"]]
surf = T5.Surface().to(dev).eval(); dec = (T5.DestDecoder() if cfg["decoder"] == "dest" else T5.SlotDecoder()).to(dev).eval(); pol = T5.Policy(D + 1 if (cfg["decoder"] != "dest" or cfg.get("len_head")) else D).to(dev).eval()
ck = torch.load(os.path.join(RD, "policy.pt"), map_location=dev); pol.load_state_dict(ck["pol"], strict=False); dec.load_state_dict(ck["dec"])   # strict=False: policies trained before POLICY=refine have no "partial" parameter (unused when REFINE=0)
surf.load_state_dict(torch.load(os.path.join(RD, "model.pt"), map_location=dev)["surf"], strict=False)   # runs trained before the language mixer have no txt layers (unused when lang=0)
dino = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(dev); MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
@torch.no_grad()
def features(img256):   # (256,256,3) uint8 dataset orientation -> (13056,) float, exactly the training features
    x = torch.from_numpy(np.array(Image.fromarray(img256).resize((224, 224), Image.BICUBIC))).to(dev).permute(2, 0, 1)[None].float() / 255.0
    with torch.autocast("cuda", dtype=torch.bfloat16): h = dino(pixel_values=(x - MEAN) / STD).last_hidden_state.float()
    g = F.adaptive_avg_pool2d(h[:, 1:].reshape(1, 16, 16, 768).permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1).reshape(16 * 768)
    return torch.cat([h[0, 0], g])
OVERLAP = os.environ.get("OVERLAP_HEAD")
BLEND = os.environ.get("BLEND_PLANS") == "1"
if OVERLAP:
    from overlap_head import OverlapHead, blend
    head = OverlapHead().to(dev).eval()
    head.load_state_dict(torch.load(OVERLAP, map_location=dev, weights_only=True))
    assert cfg["decoder"] == "dest" and cfg["cuts"] == "fixed" and not REFINE and DESTINATION_TEST == "normal"
tasks_json = {re.sub(r"[^a-z0-9 ]", "", v.lower()).strip(): int(k) for k, v in json.load(open(os.path.join(ROOT, "tasks.json"))).items()}
def task_index(lang):
    key = re.sub(r"[^a-z0-9 ]", "", lang.lower()).strip(); assert key in tasks_json, f"task not in dataset: {lang}"; return tasks_json[key]
print("models loaded; starting simulator", flush=True); sim = Sim(port=PORT, log=f"/workspace/sim/server_{PORT}.log"); print("simulator up", flush=True); results = []; t_all = time.time()
for suite in SUITES:
    tids = range(10) if TASKS == "all" else [int(x) for x in TASKS.split(",")]
    for tid in tids:
        succ = 0; lens_all = []; steps_all = []
        for init in range(INIT_START, INIT_START + N_INIT):
            r = sim.reset(suite, tid, init); task = task_index(r["task"]); max_steps = r["max_steps"]; t_ep = time.time(); r0_task = r["task"]
            if init == 0: print(f"[{suite} task {tid}] '{r['task']}' -> dataset task {task}, max {max_steps} steps", flush=True)
            X = []; ema = None; z_hist = None; U = []; done = False; success = False; t = 0; chunk_lens = []
            prng = np.random.default_rng(1000 * tid + init); p_start = int(prng.integers(25, 61)); p_dir = prng.standard_normal(2); p_dir /= np.linalg.norm(p_dir)
            fr = dict(img=[], wrist=[], state=[], feat=[], z=[], zend=[], move=[], action=[], arrive=[], eef_px=[], plan_start=[], plan_world=[], plan_px=[]) if (FULLREC and init == 0) else None; k_id = -1
            if fr is not None: scale_m = 0.0126   # metres per unit of commanded delta (least-squares fit on demos, same for every task)
            plans = []
            captured = False
            s = None; token = None; zend = None; dmin = None; since_best = 0; slot_actions = None; slot_i = 0; rec = dict(frames=[], states=[], actions=[]) if init == 0 else None
            with torch.no_grad():
                while t < max_steps and not done:
                    if PAIR_DIR and not captured and t % 4 == 0:
                        pair = sim.grip_pair()
                        if pair is not None:
                            np.savez_compressed(os.path.join(PAIR_DIR, f"{suite}_{tid}_{init}.npz"), **pair)
                            captured = True
                    f = features(r["img"]); ema = f if ema is None else cfg["alpha"] * f + (1 - cfg["alpha"]) * ema; X.append((ema - x_mean) / x_std)
                    Xt = torch.stack(X)[None]; z = surf(Xt, torch.ones(1, len(X), dtype=torch.bool, device=dev), **words_for(task))[0]; zt = z[-1]
                    if s is None:   # start a new chunk: predict its token from the task, the scene and the past tokens
                        Uk = torch.zeros(1, len(U) + 1, 2 * D, device=dev)
                        for j, (zs_j, tok_j) in enumerate(U): Uk[0, j, :D] = zs_j; Uk[0, j, D:] = tok_j
                        P = pol(torch.tensor([task], device=dev), z[0][None], Uk)[0, len(U)]; s = t; k_id += 1
                        if cfg["decoder"] == "dest": token = P[:D]; zend = zt + token; dmin = float((zend - zt).norm()); since_best = 0; pbest = 0.0; n_hat = int(np.clip(round(math.exp(float(P[D]))), 1, MAX_CHUNK)) if cfg.get("len_head") else MAX_CHUNK
                        else:
                            token = P[:D]; n_hat = int(np.clip(round(math.exp(float(P[D]))), 1, MAX_CHUNK)); slot_actions = dec(token[None], n_hat)[0]; slot_i = 0
                            if fr is not None:   # the baseline's whole plan at this moment: integrate the chunk's xyz deltas from the current hand position
                                plan = (slot_actions.cpu().numpy() * a_std.cpu().numpy() + a_mean.cpu().numpy())[:, :3]; pw = r["state"][:3] + scale_m * np.cumsum(plan, axis=0); pr = sim.project(pw)
                                fr["plan_start"].append(t); fr["plan_world"].append(pw.astype(np.float32)); fr["plan_px"].append(np.array(pr["px"], np.float32))
                    if cfg["decoder"] == "dest":
                        if REFINE > 0 and t > s and (t - s) % REFINE == 0:   # refine the destination of the current move from the partial move
                            Uk = torch.zeros(1, len(U) + 1, 2 * D, device=dev)
                            for j, (zs_j, tok_j) in enumerate(U): Uk[0, j, :D] = zs_j; Uk[0, j, D:] = tok_j
                            Pr = pol(torch.tensor([task], device=dev), z[0][None], Uk, torch.cat([z[s], zt - z[s]])[None])[0, -1]; token = Pr[:D]; zend = z[s] + token
                            if cfg.get("len_head"): n_hat = int(np.clip(round(math.exp(float(Pr[D]))), 1, MAX_CHUNK))
                        if OVERLAP and t == s:
                            zend = head.destination(zt, token)
                        execution_dest = zend
                        if DESTINATION_TEST == "zero":
                            execution_dest = z[s]
                        elif DESTINATION_TEST == "previous" and U:
                            execution_dest = z[s] + U[-1][1]
                        hq = z[s:][None]; a = dec(hq, execution_dest[None], z[s][None], torch.zeros(1, len(hq[0]), dtype=torch.bool, device=dev))[0, -1]
                        if OVERLAP and BLEND:
                            plans.append(head.actions(zt, zend, a))
                            plans = plans[-head.horizon:]
                            a = blend(plans)
                        d = float((zend - zt).norm()); L = t - s + 1; D0 = float(token.norm()) + 1e-6
                        if PROG > 0: prog = float(torch.dot(zt - z[s], token)) / (D0 * D0); since_best = 0 if prog > pbest + 0.02 else since_best + 1; pbest = max(pbest, prog)
                        else: since_best = 0 if d < dmin - 1e-6 else since_best + 1
                        dmin = min(dmin, d)
                        if cfg["cuts"] == "fixed": end = L >= cfg["seg_len"]
                        elif FORCE_SEG > 0: end = L >= FORCE_SEG      # diagnostic: switch moves on a clock regardless of arrival (tests whether the collapse is the switching rule, not the chunking)
                        elif PROG > 0: end = (L >= MIN_CHUNK and prog >= PROG) or (STALL > 0 and L >= MIN_CHUNK and since_best >= STALL) or L >= MAX_CHUNK
                        else: end = (L >= MIN_CHUNK and d < ARRIVE * D0) or (L >= 10 and d > dmin + ARRIVE * D0) or (STALL > 0 and L >= MIN_CHUNK and since_best >= STALL) or (TIME_FACTOR > 0 and L >= TIME_FACTOR * n_hat) or L >= MAX_CHUNK
                    else:
                        a = slot_actions[slot_i]; slot_i += 1; end = slot_i >= len(slot_actions)
                    act = (a * a_std + a_mean).cpu().numpy(); act[6] = 1.0 if act[6] > 0 else -1.0; act[:6] = np.clip(act[:6], -1, 1)
                    if PERTURB > 0 and p_start <= t < p_start + 8: act[:2] = np.clip(act[:2] + PERTURB * p_dir, -1, 1)   # external push: same timing and direction for every controller on this episode
                    if rec is not None: rec["states"].append(r["state"]); rec["actions"].append(act.copy()); (rec["frames"].append(r["img"][::2, ::2]) if t % 4 == 0 else None)
                    if fr is not None: fr["eef_px"].append(np.array(sim.project(r["state"][None, :3])["px"][0], np.float32)); fr["img"].append(r["img"]); fr["wrist"].append(r.get("wrist", r["img"])); fr["state"].append(r["state"]); fr["feat"].append(ema.cpu().numpy().astype(np.float16)); fr["z"].append(zt.cpu().numpy()); fr["zend"].append((zend if zend is not None else zt).cpu().numpy()); fr["move"].append(k_id); fr["action"].append(act.copy()); fr["arrive"].append(float((zend - zt).norm() / (token.norm() + 1e-6)) if (zend is not None and token is not None) else 0.0)
                    r = sim.step(act); t += 1; done = r["done"]; success = r["success"]
                    if t % 50 == 0 and init == 0 and tid == (0 if TASKS == "all" else int(TASKS.split(",")[0])): print(f"    step {t}  {(time.time()-t_ep)/t*1000:.0f} ms/step", flush=True)
                    if end or done: chunk_lens.append(t - s); U.append((z[s], token)); s = None
            if fr is not None:
                plans = {k: fr.pop(k) for k in ["plan_start", "plan_world", "plan_px"]}; M = np.array(sim.project(r["state"][None, :3])["M"], np.float32)
                np.savez_compressed(os.path.join(FR_DIR, f"{suite}_t{tid}_init{init}.npz"), task=r0_task, success=success, steps=t, chunk_lens=np.array(chunk_lens), cam_M=M, plan_start=np.array(plans["plan_start"]), plan_world=np.array(plans["plan_world"], dtype=object), plan_px=np.array(plans["plan_px"], dtype=object), **{k: np.array(v) for k, v in fr.items()})
            succ += int(success); lens_all += chunk_lens; steps_all.append(t)
            if rec is not None: np.savez_compressed(os.path.join(OUT, f"{TAG}_{suite}_t{tid}_ep0.npz"), frames=np.array(rec["frames"]), states=np.array(rec["states"]), actions=np.array(rec["actions"]), chunk_lens=np.array(chunk_lens), success=success)
            print(f"[{suite} task {tid} init {init}] {'SUCCESS' if success else 'fail'} steps {t} chunks {len(chunk_lens)} mean len {np.mean(chunk_lens):.1f}  ({time.time()-t_all:.0f}s)", flush=True)
        results.append(dict(suite=suite, task=tid, task_index=task, init_start=INIT_START, n=N_INIT, success=succ / N_INIT, mean_steps=float(np.mean(steps_all)), mean_chunk_len=float(np.mean(lens_all)), chunk_lens=lens_all))
        json.dump(dict(run=RUN, cfg=cfg, destination_test=DESTINATION_TEST, overlap_head=OVERLAP, blend_plans=BLEND, arrive=ARRIVE, max_chunk=MAX_CHUNK, stall=STALL, min_chunk=MIN_CHUNK, refine=REFINE, prog=PROG, time_factor=TIME_FACTOR, force_seg=FORCE_SEG, results=results), open(os.path.join(OUT, f"{TAG}.json"), "w"), indent=1)
        print(f"== {suite} task {tid}: success {succ}/{N_INIT}", flush=True)
sim.close()
for suite in SUITES: rs = [x for x in results if x["suite"] == suite]; print(f"SUITE {suite}: success {np.mean([x['success'] for x in rs]):.3f} over {len(rs)} tasks x {N_INIT}", flush=True)
print("DONE sim_eval", RUN, flush=True)
