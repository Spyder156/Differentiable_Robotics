# Overnight report, 2026-12-21 (night of 20 → 21 Dec)

**TL;DR (updated 22 Dec).** Chunker: finds motion boundaries from images (gripper-flip hit 0.58 vs 0.25 random). Decoder:
treating a chunk as a destination on the manifold and decoding it every frame beats executing the chunk open loop by 28
points in closed-loop LIBERO (0.75 vs 0.47, same chunking, same model). Chunking at motion boundaries does not beat fixed
chunks at matched token count, offline (3 seeds) or closed loop (best 0.63 vs 0.69 / 0.75). Pod `irm18g4r43vnmm` is
still up (0.89 $/h, simulator and all data on it).

Mandate: "First, fix the chunking ... run many changes and experiments and make sure you make this idea work."

## 1. Chunking: fixed

**What was wrong.** Both the straight-piece fit and the coherence chunker (|net displacement| / path length with a
threshold) ask "is this piece straight enough?". A smoothed surface curls gently *everywhere*, so every piece reaches the
threshold after the same number of frames: equal tiles so dense that hits mean nothing (c* 0.9: 33 cuts/episode, gripper
hit 0.92 vs 0.68 random; c* 0.85: 26 cuts, 0.84 vs 0.59; repeatability 0.82 = random). Making the threshold noise-aware (structure-function floor) fixed the
synthetic test but not the real surfaces.

**What works: cut at the interesting turns** (`encoder/chunk_turns.py`).
- Velocity-change profile at scale w: D⁻ = h_t − h_{t−w}, D⁺ = h_{t+w} − h_t, r(t) = |D⁺ − D⁻| / (|D⁺| + |D⁻|).
  0 = the flow continues unchanged; 0.71 = 90° turn at equal pace; 1 = stop, start or reversal. Scale-free, averaged
  over w ∈ W so per-frame jitter cancels.
- Boundary = a local maximum of r that stands out from its surroundings by ≥ `prominence` (a turn *concentrated in
  time*, relative to the gentle curling around it). No corners, no fixed length, no fixed count. A uniform arc gives no cut.
- Known-answer tests (all pass): three motions with gradual bends at position noise up to 0.1 (per-step SNR < 1) → cuts
  within 3 frames of truth; uniform 90° arc → no cut; stop-and-go → cuts at the pause.

**Real data** (379 held-out LIBERO-10 episodes, never used for anything trained; `chunk_eval.py`, results in
`encoder/results/chunk_eval_turns/`). "hit" = fraction of events with a cut within ±4 frames; random = same number of
cuts placed at random. Gripper flips are a proxy for grasp/release; "eef stops" = local minima of hand speed (from the
robot state, used only as a check, never as an input).

| surface | prominence | chunks / episode | length p10 / med / p90 (frames) | gripper-flip hit (random) | eef-stop hit (random) |
|---|---|---|---|---|---|
| smoothed DINO σ4 | 0.10 | 9 | 12 / 24 / 51 | 0.58 (0.25) | 0.69 (0.25) |
| smoothed DINO σ4 | 0.15 | 6 | 14 / 39 / 72 | 0.54 (0.17) | 0.60 (0.17) |
| smoothed DINO σ4 | 0.20 | 5 | 16 / 54 / 94 | 0.48 (0.12) | 0.51 (0.12) |
| Inertia v1b σ2 | 0.10 | 12 | 9 / 18 / 36 | 0.63 (0.34) | 0.71 (0.34) |
| Inertia v1b σ2 | 0.20 | 9 | 11 / 24 / 58 | 0.57 (0.24) | 0.62 (0.24) |
| coherence c* 0.9 (old) | – | 33 | 5 / 8 / 12 | 0.92 (0.68) | – |

Lengths vary 4× within an episode (p10 → p90): the long first reach is one chunk, the grasp is a short one.
Figures: `profiles_task0.png` (the profile peaks at grasp/release on both surfaces), `strips_task{0,3,7}.png`
(chunks of 11 demos per task, gripper flips and hand stops marked). Rerun: `demo_0000_*.rrd` (camera, manifold with the
current chunk, hand path at uniform scale, chunk strip with the profile).

## 2. Tokeniser comparison (fair decoder, fixed boundaries)
`encoder/tokenizer_train3.py`, runner `pod_tokenizer3c.sh`, results `encoder/results/tokenizer3/` (`summary.png`, `summary.json`).
Same model for every chunker: A = smoothed DINO (σ4) → Linear 256; B = 3-layer transformer over the episode; token =
tok([mean h ; h_end − h_start ; log length]); the action head sees ONLY the token and the frame's time since the chunk
start (in frames, sinusoidal: the same information for every chunker; the old phase-fraction conditioning favoured fixed
chunks). Boundaries are computed on the input surface before training and never move. Gripper baseline removed.
Train = Spatial/Object/Goal (1183 episodes), val = 10% of those suites (in-distribution), held-out = LIBERO-10 (379).
1500 steps, numbers at the best-val step. Lower is better (L1 on normalised 7-d actions).

| chunker | chunks / episode (all suites) | length p10/med/p90 | stage 1 val | stage 1 held-out |
|---|---|---|---|---|
| fixed 10 | 14 | 10/10/10 | **0.250** | 0.604 |
| fixed 25 (matched to turns 0.10) | 6 | 18/25/25 | 0.297 | 0.610 |
| turns, DINO, prom 0.10 | 5 | 13/25/52 | 0.333 | 0.607 |
| turns, Inertia v1b, prom 0.10 | 5 | 10/22/47 | 0.323 | 0.592 |
| fixed 37 (matched to turns 0.15) | 4 | 19/37/37 | 0.325 | 0.612 |
| turns, DINO, prom 0.15 | 4 | 14/37/69 | 0.349 | **0.590** |

Reading: reconstructing an episode's actions from one token per chunk is easier with more tokens (fixed 10 wins
in-distribution) and, at matched count, slightly easier with fixed chunks in-distribution; on unseen tasks all chunkers
land within 0.02 of each other. This stage does not separate the chunkers.

## 3. Next-move stage (policy on the manifold)
Stage 2 of the same script: a causal transformer over [scene token ; Z_1 … Z_k] predicts the next token Z_{k+1} and its
length; the frozen stage-1 decoder turns the predicted token into actions. Loss = L2 on the token + L1 on the decoded
actions of the next chunk + log-length. Metrics: next-chunk action L1 (teacher forced, true past tokens) and a
30-frame autoregressive rollout from every chunk start (predict token → decode its frames → append → repeat).

| chunker | chunks / episode | next chunk, val | next chunk, held-out | 30-frame rollout, val | 30-frame rollout, held-out |
|---|---|---|---|---|---|
| fixed 10 | 14 | **0.295** | 0.680 | **0.339** | 0.709 |
| fixed 25 | 6 | 0.363 | 0.698 | 0.373 | 0.712 |
| turns, DINO, 0.10 | 5 | 0.398 | 0.705 | 0.417 | 0.733 |
| turns, Inertia v1b, 0.10 | 5 | 0.385 | 0.751 | 0.424 | 0.763 |
| fixed 37 | 4 | 0.392 | 0.699 | 0.380 | 0.709 |
| turns, DINO, 0.15 | 4 | 0.410 | **0.656** | 0.427 | **0.691** |

**Three seeds** (seed = model init and batch order; `pod_tokenizer3_seeds.sh`, `summary_seeds.json`), mean ± sd:

| chunker | stage 1 val | stage 1 held-out | next chunk val | next chunk held-out (per seed) | rollout val | rollout held-out (per seed) |
|---|---|---|---|---|---|---|
| turns 0.15 (4 chunks) | 0.349 ± 0.001 | 0.595 ± 0.005 | 0.411 ± 0.002 | 0.733 ± 0.089 (0.656, 0.831, 0.714) | 0.430 ± 0.003 | 0.754 ± 0.070 (0.691, 0.830, 0.742) |
| fixed 37 (4 chunks) | 0.325 ± 0.001 | 0.619 ± 0.007 | 0.393 ± 0.002 | 0.716 ± 0.025 (0.699, 0.745, 0.704) | 0.382 ± 0.003 | 0.733 ± 0.023 (0.709, 0.756, 0.735) |
| turns 0.10 (5 chunks) | 0.333 ± 0.001 | 0.609 ± 0.005 | 0.399 ± 0.001 | 0.752 ± 0.081 (0.705, 0.845, 0.706) | 0.416 ± 0.004 | 0.765 ± 0.066 (0.733, 0.841, 0.722) |
| fixed 25 (6 chunks) | 0.297 ± 0.001 | 0.609 ± 0.010 | 0.362 ± 0.001 | 0.716 ± 0.027 (0.698, 0.746, 0.702) | 0.373 ± 0.000 | 0.724 ± 0.023 (0.712, 0.750, 0.710) |

Reading, honestly:
- **In-distribution (the LIBERO benchmark setting: test tasks = training tasks), fixed chunks win at every matched count**,
  with a spread over seeds of ±0.002, so the gaps (0.362 vs 0.399 at 5–6 tokens; 0.393 vs 0.411 at 4) are real.
  More, shorter tokens win overall (fixed 10: 0.295). A fixed token is a stationary problem ("the next 25 frames"); a turn
  token spans 13–69 frames and its length must be predicted too, and a length error misaligns the decoded actions.
- **On unseen tasks (LIBERO-10) the seed-0 win of turn tokens (0.656) does not survive seeds**: turn-token policies vary
  ±0.08–0.09 across seeds on unseen tasks, fixed-chunk policies ±0.025; the means are equal or worse for turn tokens.
- **Where the gap sits: in the decoder, not in the prediction.** Next-chunk L1 minus stage-1 L1 (in-distribution) is the
  cost of *predicting* the next token instead of reading it off the surface: turns 0.10 0.066, fixed 25 0.065, turns 0.15
  0.062, fixed 37 0.068. Identical. The next move on the manifold is predicted equally well for motion tokens; the whole
  deficit is stage 1, i.e. squeezing a 13–69-frame motion into one [mean ; displacement ; log length] token and decoding
  its frames from that vector plus a clock. Fixed chunks are easier to decode because every token covers the same span.
- Turn cuts on the Inertia surface are worse than on smoothed DINO in both settings.
- **The idea is not demonstrated by these offline numbers.** The chunker finds motion boundaries (section 1), but a
  motion token is not easier to predict than a fixed-length one for this 5.5M-parameter image-only model, and it is
  less stable on unseen tasks. I did not change the idea to force a win.

**Does mixing (B) keep the boundaries?** `chunk_on_B.py`: chunking B's output surface (trained only through the action
loss) with the same turn chunker recovers 46% of the input-surface cuts; gripper-flip hit drops from 0.58 to 0.37, hand-stop
hit from 0.69 to 0.39 (random 0.20–0.25). Nothing in the loss asks B to keep the turns, so it blurs them. Chunking after
mixing (the pipeline as drawn) needs a term that preserves the surface's turns, or the cuts must come from A.

Rerun recordings of the full pipeline (camera | A manifold | B manifold | hand path, uniform scale | chunk strip with the
velocity-change profile | true vs decoded actions): `encoder/results/tokenizer3/tok4_turns_dino/viz/demo_0000_*.rrd`,
`demo_0018_*.rrd`, and `tok4_fixed_len25/viz/demo_0000_*.rrd` for the fixed baseline.

## 4. Inertia v1c (image-only pace target)
v1b's pace loss used the robot state (end-effector + finger displacement) as its target, which is why the surface collapsed
towards arm pose (retrace 0.13). v1c replaces it with an image-only target: the mean change of the 32×32 grey frame
(`train_encoder.py PACE=pixel`, otherwise v1b's recipe: full fine-tune, centred cosine anchor, VICReg variance, 6000 steps).
Held-out LIBERO-10 geometry (`encoder/results/encoder_v1c_step6000/`):

| metric | frozen DINO | v1b | v1c |
|---|---|---|---|
| bend per frame, median | 101° | 45° | 40° |
| bend at gap 3, median | 101° | 32° | 29° |
| pause floor | 0.47 | 0.22 | 0.22 |
| 1px-shift / next-frame step | 1.38 | 0.89 | 0.93 |
| peak repeatability per task (gap 1) | 1.6 | 2.9 | 2.9 |
| gripper events near a bend peak (gap 3) | 0.48 (0.25 random) | 0.64 | 0.65 |

Same smoothness without any robot state in the training signal. Retrace / dimensionality / probes: see the verification
line below (ten-encoder protocol, `verify_encoder.py`).
v1c verification (`encoder/results/encoder_v1c_step6000/verify/`): dims for 90% variance 7 (v1b 8, frozen 66);
probes eef xyz R² 0.937 (v1b 0.945), gripper command 0.78 (0.79), task 0.99; **retrace 0.138 (v1b 0.131, frozen 0.436)**:
the image-only pace target did NOT fix the retrace collapse. The collapse towards "what moves" comes from the
straightness/pace objectives themselves, not from the robot-state target. v1c features for all episodes are on the pod
(`encoder_v1c/features_all`) but were not used downstream.

## 5. What is NOT done / honest limits
- "Make the idea work": the chunker now works as a motion-boundary finder (section 1). The downstream advantage of motion
  tokens is NOT shown: fixed chunks are better in-distribution and equal-or-better on unseen tasks over 3 seeds
  (sections 2–3). I did not change the idea to force a win.
- What this test cannot say: whether motion tokens help a *large* policy (pi0.5-scale, language-conditioned) in closed
  loop. The proxy here is a 5.5M-parameter image-only model decoding actions from one token per chunk.
- No closed-loop LIBERO run tonight: that needs the tokeniser inside pi0.5's action expert (multi-day), or a LIBERO sim
  environment on the pod (Python 3.8 stack). All numbers above are offline (val = training suites, held-out = LIBERO-10).
- Repeatability across demos is measured with a crude histogram test (time-normalised cut positions); demos differ in
  pace, so a DTW-aligned test would be fairer.

## 7. Day 2 (21 Dec): the destination decoder (v4)
Decision (Raghav, morning): work on the decoder, in the spirit of ACT but for our tokens, keeping the enriched per-frame
embedding. `encoder/tokenizer_train4.py`, runner `pod_tokenizer4b.sh`, results `encoder/results/tokenizer4/`.

What changed:
- **B is causal** (attention to the past only), so h_t exists at run time. Cuts still come from the smoothed A surface.
- **Token = the move on the manifold**: Δ_k = h_end − h_start of the chunk. Nothing else.
- **Decoder = ACT with time slots replaced by points on the surface.** Per frame: query q_t = W_q[h_t ; h_end − h_t]
  ("where I am, what remains"), memory = {W_m Δ_k, W_s h_start}, a 2-layer transformer decoder with causal self-attention
  over the chunk's frames so far, linear head → 7-d action. No clock, no length: every frame asks the same question and
  the chunk ends when h_t reaches h_end. Checked on synthetic data: causal in B, chunks independent, causal within a chunk,
  moving the destination changes every frame of its chunk and no other.
- **Policy predicts Δ_{k+1}** from [scene ; (h_start, Δ)_1..k]; the decoder turns it into actions with the true h_t
  (observation teacher forcing). No length head. Rollout = predicted tokens fed back, switch times from the demo.
- Variants queued: decoder fine-tuned jointly with the policy on predicted destinations (FT2, ACT-style joint training);
  destination jitter during stage 1 (DEST_NOISE 0.2) so the decoder tolerates imperfect predictions.

Results (`encoder/results/tokenizer4/summary_seeds.json`; 1500 steps per stage, best-val step; L1 on normalised actions):

| chunker | seeds | stage 1 val | stage 1 held-out | next move val | next move held-out | rollout val | rollout held-out |
|---|---|---|---|---|---|---|---|
| turns 0.10 (5 tokens) | 3 | 0.264 ± 0.001 | 0.626 ± 0.011 | 0.439 ± 0.004 | 0.914 ± 0.006 | 0.427 ± 0.002 | 0.931 ± 0.008 |
| fixed 25 (6 tokens) | 3 | 0.255 ± 0.001 | 0.609 ± 0.011 | 0.420 ± 0.002 | 0.879 ± 0.025 | 0.409 ± 0.002 | 0.882 ± 0.017 |
| turns 0.15 (4 tokens) | 3 | 0.266 ± 0.001 | 0.634 ± 0.010 | 0.424 ± 0.002 | 0.905 ± 0.059 | 0.408 ± 0.004 | 0.965 ± 0.052 |
| fixed 37 (4 tokens) | 3 | 0.257 ± 0.001 | 0.617 ± 0.004 | 0.423 ± 0.005 | 0.893 ± 0.020 | 0.393 ± 0.004 | 0.913 ± 0.019 |
| fixed 10 (14 tokens, 1 seed) | 1 | 0.244 ± 0.000 | 0.610 ± 0.000 | 0.360 ± 0.000 | 0.842 ± 0.000 | 0.384 ± 0.000 | 0.912 ± 0.000 |

Decoder variants (stage 2 re-run on the same stage-1 models):

| run (seed 0) | next move val | next move held-out | rollout val | rollout held-out |
|---|---|---|---|---|
| turns 0.10, decoder frozen | 0.441 | 0.912 | 0.426 | 0.921 |
| turns 0.10, decoder fine-tuned with the policy | 0.330 | 0.807 | 0.339 | 0.842 |
| turns 0.10, destination jitter in stage 1 | 0.416 | 0.888 | 0.409 | 0.916 |
| fixed 25, decoder frozen | 0.421 | 0.903 | 0.410 | 0.896 |
| fixed 25, decoder fine-tuned with the policy | 0.327 | 0.784 | 0.325 | 0.795 |
| fixed 25, destination jitter in stage 1 | 0.403 | 0.880 | 0.394 | 0.877 |

Reading:
- **Stage 1 (decoding a motion from its token) is fixed.** v3 gap at matched count 0.036 → v4 gap 0.010, and both chunkers
  improved by 0.04 to 0.07. The destination decoder is the right decoder for variable-length motions.
- **Next move with a frozen decoder is worse than v3 for everyone** (val 0.41 vs 0.36–0.40, held-out 0.86–0.91 vs 0.70):
  the decoder now depends on the exact destination, so a predicted-destination error hits every frame. Fine-tuning the
  decoder together with the policy (ACT-style joint training) repairs it fully: next move val 0.441 → 0.330 (turns) and
  0.421 → 0.327 (fixed); rollout 0.339 vs 0.325. This is the best in-distribution number of the whole project at 5–6 tokens.
- **Motion tokens and clock tokens are at parity with joint training** in-distribution (0.330 vs 0.327, seed 0); with the
  frozen decoder clock tokens keep a small, consistent lead (0.439 ± 0.004 vs 0.420 ± 0.002 over 3 seeds) and stay ahead
  on unseen tasks (0.91 vs 0.88), where the next destination of an unseen task cannot be known without language.
  Joint training over 3 seeds (`summary_ft2.json`):

| chunker, decoder fine-tuned with the policy | seeds | next move val | next move held-out | rollout val | rollout held-out |
|---|---|---|---|---|---|
| turns 0.10 | 3 | 0.330 ± 0.000 | 0.792 ± 0.014 | 0.339 ± 0.001 | 0.825 ± 0.014 |
| fixed 25 | 3 | 0.326 ± 0.002 | 0.769 ± 0.014 | 0.323 ± 0.001 | 0.783 ± 0.011 |
| turns 0.15 | 3 | 0.330 ± 0.001 | 0.766 ± 0.014 | 0.340 ± 0.001 | 0.826 ± 0.012 |
| fixed 37 | 3 | 0.331 ± 0.001 | 0.754 ± 0.023 | 0.320 ± 0.000 | 0.772 ± 0.022 |
| fixed 10 | 1 | 0.301 ± 0.000 | 0.754 ± 0.000 | 0.312 ± 0.000 | 0.798 ± 0.000 |

  Next move: parity to within 0.004 at both token counts. Rollout: clock tokens ahead by 0.017 to 0.020 in-distribution
  and by 0.01 to 0.05 on unseen tasks, consistently across seeds. Fixed 10 (14 tokens) remains the best single number.
- Still no improvement over fixed chunks in these offline metrics. What the offline test cannot measure is what
  section 2.6 of the method note claims: reactivity inside a chunk and re-planning at motion ends. That needs the
  closed loop.

## 8. Day 2, evening: closed loop in the LIBERO simulator
Built: LIBERO (robosuite 1.4.1, MuJoCo EGL) in a Python 3.8 venv on the pod, driven over a socket by the policy process
(`sim/sim_server.py`, `sim/sim_client.py`). Plumbing checks: rendered frames match the dataset frames after the 180°
rotation (mean difference 4–8 grey levels vs 50–100 unrotated, `sim/check_frames.py`); online DINO features reproduce the
stored ones (relative error 0.008, `sim/check_features.py`); replaying a demo's recorded actions from its init state
reproduces the demo (0.5 cm) and succeeds (`sim/check_replay.py`).
Stack v5 (`encoder/tokenizer_train5.py`): causal EMA input (α 0.25), causal B, task-id embedding as the stand-in for
language, destination decoder, policy and decoder trained jointly. Baselines on the same stack: fixed 25 and fixed 10
with the destination decoder (closed loop), and fixed 10 with the time-slot decoder executed open loop (how ACT / pi0.5
run a chunk). Benchmark: LIBERO Spatial, Object, Goal, 10 tasks × 10 init states each, 300 episodes per method
(`sim/sim_eval.py`, results `sim/results/closed_loop/`).

| controller | Spatial | Object | Goal | overall | mean steps | chunk length at run time |
|---|---|---|---|---|---|---|
| fixed 10, destination decoder, closed loop | 0.71 | 0.85 | 0.70 | **0.753** | 151 | 9.7 |
| fixed 25, destination decoder, closed loop | 0.55 | 0.85 | 0.66 | 0.687 | 159 | 23.6 |
| motion tokens: turn cuts, destination decoder, arrival rule (first rule) | 0.54 | 0.48 | 0.59 | 0.537 | 186 | 29.4 |
| fixed 10, time-slot decoder, open loop (ACT / pi0.5 style) | 0.28 | 0.56 | 0.56 | 0.467 | 194 | 7.8 |

Termination rules and refinement for the motion-token controller (same 300 episodes each; `sim/results/closed_loop/`):

| motion-token controller variant | success | run-time chunk p10/50/90 |
|---|---|---|
| finer motions, prominence 0.05, time budget | **0.633** | 10/17/28 |
| finer motions, prominence 0.07, time budget | 0.623 | 10/17/32 |
| prominence 0.10, time budget per move (policy predicts the move's duration; end on arrival or at 1.3× the budget) | 0.580 | 8/12/36 |
| time budget + destination refined every 5 frames from the partial move | 0.563 | 8/11/45 |
| first arrival rule (distance < 0.25 of the move, or moving away, cap 80) | 0.537 | 10/17/65 |
| stall rules (end when the distance or progress stops improving), 4 variants | 0.00 to 0.38 | 6–12 |
| fixed 25 + destination refinement (for comparison) | 0.520 | 25 |

Reading:
- **The destination decoder is a real win over how chunks are executed today**: with the same 10-frame chunks, re-reading
  the camera every frame through (z_t, z_end − z_t) lifts success from 0.47 to 0.75.
- **The motion-token chunking is not**: finer motions help (prominence 0.10 → 0.07 → 0.05: 0.580 → 0.623 → 0.633, with
  7 chunks per episode of median 18 frames) but fixed chunks stay ahead at every matched count (fixed 25: 0.687 at 6
  chunks; fixed 10: 0.753 at 14). Shorter re-prediction intervals win for both families; where the boundaries fall does
  not change the outcome on these tasks.
- Stall detection on the manifold distance is a dead end: per-frame noise triggers it every 6–12 frames, the token history
  stops resembling training and the policy collapses. Destination refinement does not help and hurts fixed chunks.
- Bookkeeping: four stall-rule runs were first evaluated with un-loaded surface weights (an edit had commented the load
  out); re-run with the weights loaded, still 0. Fixed in `sim/sim_eval.py`.

## 9. Night 2 (22 Dec): language-aware mixing and the leader
**Language in the mixer.** Stage B now attends to the task sentence (CLIP text tokens; words see words, frame t sees all
words and frames ≤ t), the task-id crutch is removed, and the policy is conditioned only through the surface. Closed loop,
seed 0, 300 episodes each:

| controller (language-conditioned, no task id) | Spatial | Object | Goal | overall, 3 seeds (mean ± sd) | per seed |
|---|---|---|---|---|---|
| fixed 10 + destination decoder | 0.69 | 0.60 | 0.57 | 0.621 ± 0.010 | 0.61, 0.63, 0.62 |
| motion tokens, prominence 0.05, time budget | 0.46 | 0.73 | 0.49 | 0.561 ± 0.029 | 0.59, 0.54, 0.55 |
| fixed 25 + destination decoder | 0.53 | 0.60 | 0.52 | 0.549 ± 0.062 | 0.56, 0.61, 0.48 |

Three seeds: motion tokens 0.561 ± 0.029 vs fixed 25 0.549 ± 0.062 at matched token count (parity, ours slightly ahead
and much less seed-sensitive); fixed 10 stays ahead at 0.621 ± 0.010. (Dataset frame rate note: the parquet metadata says
10 fps, but demo actions replay 1:1 at the simulator's 20 Hz control step, so one frame = one 20 Hz step.)

Variants of the motion-token controller with language (seed 0, 300 episodes): prominence 0.03 (finer) 0.580; time budget
factor 1.0 instead of 1.3: 0.460; arrival radius 0.35 instead of 0.25: 0.523. The 0.05 / 1.3 / 0.25 setting stays the best.

**Disturbance test** (`sim_eval.py PERTURB=0.6`: once per episode, at a random step between 25 and 60, a lateral push of
0.6 is added to the executed xy action for 8 steps; same timing and direction for every controller on a given episode;
task-id models, 300 episodes each):

| controller | no push | with push | drop |
|---|---|---|---|
| fixed 10 + destination decoder | 0.753 | 0.447 | −0.31 |
| fixed 25 + destination decoder | 0.687 | 0.450 | −0.24 |
| motion tokens, prominence 0.05, time budget | 0.633 | 0.400 | −0.23 |
| fixed 10, open-loop chunk | 0.467 | 0.277 | −0.19 |

Under the push the closed-loop controllers keep a 12–17 point lead over the open-loop chunk, but the motion-token
controller does not degrade less than fixed chunks; the reactivity advantage belongs to the decoder, not to the chunking.

**pi0.5 on the same episodes.** LeRobot's PyTorch port runs on an H100 pod. Two findings on the way: (1) LeRobot's own
LIBERO environment aborts in the renderer after ~50 steps, so pi0.5 is driven through our simulator harness (both cameras
rotated as in the dataset, 8-d state, language; checked against dataset frames: state within 0.004, images within 5–11 grey
levels); (2) the `lerobot/pi05_libero` checkpoint ships without normalisation statistics and drifts to 0% in closed loop
even though it reproduces demo actions on dataset frames; `lerobot/pi05_libero_finetuned` (LeRobot's fine-tune, with
statistics) tracks a demo at 2.2 cm and succeeds, so it is the baseline. Plumbing checks: `sim/check_pi05_actions.py`,
`check_state.py`, `check_pi05_sim.py`.

**Hybrid: the leader's backbone plans, our action side executes.** At every move start, pi0.5's frozen VLM prefix (images,
state, sentence) is pooled and a small head (MLP, trained in minutes on 13,795 chunk starts) predicts the destination Δ and
the duration of the move in our manifold; our DINO + language-aware surface + destination decoder then steers every frame
until arrival or the time budget. pi0.5 itself predicts 50 actions and executes 10 before looking again.

Three suites, 10 tasks × 10 init states each, identical episodes for both controllers (`sim/results/leader/`):

| controller | Spatial | Object | Goal | mean over 300 episodes |
|---|---|---|---|---|
| pi0.5 (LeRobot fine-tune, as released) | 0.90 | 0.88 | 0.87 | **0.883** |
| hybrid: pi0.5 backbone → our destination head → our executor | 0.86 | **0.93** | 0.57 | 0.787 |
| our full stack, language, one camera, 5.5M params (3 seeds) | 0.46 | 0.73 | 0.49 | 0.561 |

Reading:
- With the leader's backbone frozen and only our action side trained (one GPU, under an hour), the hybrid **beats pi0.5 on
  LIBERO-Object (0.93 vs 0.88)**, sits 4 points under it on Spatial, and loses on Goal (0.57 vs 0.87).
- Goal is where the planner is weakest: multi-step goals ("open the top drawer and put the bowl inside") need the move
  sequence to be planned with history; the head is a memoryless MLP on the pooled prefix of the current frame. Per task
  (Goal, hybrid vs pi0.5): 0.1/0.7, 0.9/1.0, 0.7/1.0, 0.4/0.6, 0.8/0.9, 0.4/0.8, 0.4/0.8, 1.0/1.0, 0.6/1.0, 0.4/0.9.
- The second hybrid (head on the statistics-complete backbone) scored 0.76 on Spatial, so the head is seed- and
  backbone-sensitive; everything above uses the first hybrid.
- A history-aware planner (causal transformer over the episode's past moves on the same features) does not fix Goal:
  0.51 vs 0.57 for the memoryless head (offline destination error 59.8 vs 58.0). The Goal gap is not about memory of past
  moves; it is more likely the destination itself (a single point in a 256-d manifold predicted by a small head from
  pooled features) being too coarse for drawer/microwave interactions. Rerun recordings of 20 hybrid episodes:
  `sim/results/rerun_hybrid/`.
- What this is and is not: it is the action side of the idea (manifold destination + every-frame decoding) matching a
  3B action expert on two of three suites from a frozen backbone and a tiny head. It is not the chunker winning, and it is
  not a full fine-tune. The obvious next steps: a sequence planner over past moves on the VLM features (for Goal), and the
  joint fine-tune of backbone + action side on the baseline's recipe.

## 10. v6: the chunking chosen by the end loss (22 Dec, afternoon)
Decision (Raghav): no cuts on the encoder output, no geometric prior on the mixer, the chunking must be whatever the end
loss prefers, the way attention placement is learned in language models. `encoder/tokenizer_train6.py`: mixer (language-
aware, causal), destination decoder and next-move policy trained jointly from step 0; cut positions from the fixed,
parameter-free turn rule applied to the mixer's own output, read from a slow copy (EMA 0.99) with no gradient through the
discrete cuts; losses per frame (decode from true destinations, decode from predicted destinations, policy regression on
stop-gradient targets). Fixed-chunk baselines under the identical joint training.

| controller (v6: mixer, decoder, policy trained jointly; cuts from the mixer's slow copy) | Spatial | Object | Goal | overall | run-time chunk p10/50/90 |
|---|---|---|---|---|---|
| fixed 25, joint training | 0.48 | 0.70 | 0.63 | 0.603 | 25/25/25 |
| fixed 10, joint training | 0.41 | 0.74 | 0.52 | 0.557 | 10/10/10 |
| cuts on the mixer's output, prominence 0.10 | 0.01 | 0.19 | 0.00 | 0.067 | 10/14/50 |
| cuts on the mixer's output, prominence 0.05 | 0.01 | 0.07 | 0.04 | 0.040 | 9/12/59 |

Offline, the loss-chosen cuts also lose (val per-frame L1 with predicted destinations 0.40–0.41 vs 0.33 for both fixed
baselines). Diagnostic on validation episodes (`encoder/diag_v6.py`): the mixer's output is not jittery (23° per frame,
same as the fixed-cut mixers), but it carries about twice as many prominent turns as the smoothed input (11–12 cuts per
episode vs 4–6), only 26–47% of them near the input-surface cuts, gripper-flip hit 0.65–0.72 vs 0.56–0.58 random. The
teacher-forced imitation loss tolerated whatever turns the surface had; chunks became short and noisy; the policy trained
on moving targets collapses in closed loop.

Conclusion: a teacher-forced per-frame imitation loss does not choose a usable chunking. It is indifferent to the number of
moves and never pays for the errors that compound when the policy feeds on its own predictions, which is what the closed
loop pays for. v6b adds a 3-move token-autoregressive rollout term: the policy's own predictions replace the true tokens in
its history and the decoded frames are scored per frame. Result (300 episodes each): fixed 10 + rollout term 0.670
(Spatial 0.53, Object 0.85, Goal 0.63; up from 0.557 without it); cuts on the mixer + rollout term 0.023. The rollout
term is a real improvement for the policy, and it moved the loss-chosen cuts towards the events (gripper-flip hit 0.84 vs
0.66 random, from 0.72 vs 0.58), but with 15 moves per episode of median 8 frames, and the closed loop still collapses.
Is the collapse the switching rule at run time (arrival / time budget on the live surface, while training defined moves
on the slow copy) rather than the chunking itself? Diagnostic: the same policies driven with clock switching at the
training median length: v6b 0.127 (from 0.023), v6 0.030 (from 0.040). A small recovery, so the switching rule is not
the cause; the tokens the imitation loss picks on the mixer's output are themselves unusable (offline, the policy predicts
them worse: 0.40 vs 0.33 per-frame L1 with predicted destinations).

Standing of the chunking question after v6/v6b: cuts on the encoder output give parity with fixed chunks; cuts on the
mixer's output chosen by the imitation loss (with or without a rollout term) collapse. The imitation loss, even with its
own predictions fed back over three moves, does not contain what the closed loop pays for in a way that selects long,
predictable moves. Best own-stack controller so far: fixed 10 + destination decoder + rollout term, language-conditioned,
0.670 (one seed; the v5 three-seed language result for fixed 10 was 0.621).

## 6. Pod / cost
Pod `irm18g4r43vnmm` (RTX 4090, 0.89 $/h) kept running all night for these jobs; see the ledger.
