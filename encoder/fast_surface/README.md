# Running the visual action-token state at control rate

A variable-length action tokenizer can spend substantial compute observing the
scene even when it delays its next plan. This study replaces the camera path
under existing geometric and direct boundary rules. The released π0.5-LIBERO
motor, its noise process, and its action horizon stay fixed.

## Three ways to maintain the same 256-D state

**Distill the complete state.** A 64-pixel exterior CNN combines a pooled
instruction embedding, the actual absolute control tick, and causal observations
at lags 0/1/2/4/8/16. It predicts the existing instruction-conditioned 256-D
state. It also learns teacher displacements and demonstrator motor commands.
The same-capacity controls isolate current-frame inference, pure latent loss,
an instruction/clock-only input, and one expensive semantic anchor at reset.
All fifteen models use 1,183 source demonstrations, 131 source validation
demonstrations, and three seeds.

**Preserve the original computation.** Cache the transformer's keys and values
for its text prefix and previous visual states. On 12,475 source/held-out
frames, the largest float32 discrepancy from full-prefix recomputation was
0.00000436. Both frozen gates reproduced all 54 source-validation and 40
previously withheld real π0.5 window decisions. Dense and cached camera paths
took 8.49 and 6.37 ms/control in that paired benchmark.

**Measure at a slower rate, advance every control.** The original camera
surface first applies a fixed affine projection to DINO. An affine projection
commutes with the original exponential filter. Every eighth command can
therefore supply an authentic 256-D visual measurement before filtering. Each
intervening command supplies a held measurement, linear extrapolation, or a
learned RGB-based innovation, then advances the original cached, task-conditioned
Transformer. A matched innovation network sees the last measured image in place
of the two most recent images. Both learned variants have three seeds and a
privileged training action objective. Proprioception and previous commands enter
the existing boundary rule separately.

## Results on ten held-out tasks

The held suite contains **379 demonstrations, 101,469 frames and 6,169 complete
16-command blocks**. Each block spends exactly two planner calls. Forty windows
have all five counterfactual cut costs from actual released π0.5 plans with common
noise. Offline comparisons replay the same expert images, measured state and previous commands for every policy. These target tasks were excluded from these students and gate fitting.
The teacher and released foundation motor have their own training provenance.

| Inference path | Standardized state error ↓ | Original geometric decision | Original free decision | Camera ms/control |
| --- | ---: | ---: | ---: | ---: |
| Full teacher, primary timing | 0 | 100% | 100% | 6.66 |
| Small causal RGB model | .830 | 92.7% | 34.9% | 2.17 |
| Small RGB with one true initial anchor | .829 | 92.8% | 48.2% | 2.27 |
| Hold entire teacher output four ticks | .088 | 83.7% | 91.4% | 1.83 |
| Hold entire teacher output eight ticks | .180 | 41.9% | 82.1% | .98 |
| Hold eighth-tick visual measurement, advance state | .096 | 88.5% | 89.2% | 1.21 |
| Causal eighth-tick visual velocity | .110 | 80.8% | 87.1% | 1.21 |
| Current-RGB innovation between measurements | .106 | 85.6% | 88.5% | 2.77 |
| Same innovation model, current pixels blocked | .103 | 86.6% | 89.1% | 3.06 |

Timing uses 800 synchronized single-camera frames per method on a shared
RTX 4090. Models receive resident 256-pixel native host images and produce a
GPU state, with actual image resizing, transfers and GPU synchronization.
The sparse-innovation timing set measured the original dense teacher at
6.46 ms and the cached dense teacher at 5.20 ms/control. Separate timing
sets have different background load. The data also include 8-stream throughput,
per-episode and percentile timings. These camera-path timings exclude the
action generator and simulator.

The dense geometric teacher chose its compulsory last opportunity on 94.8%
of target blocks. The high decision agreement of the small RGB model therefore
does not establish successful transfer. The report includes teacher non-deadline
recall and chance-adjusted agreement. Relative to simple visual holding, the
learned innovation increased task-macro state error by .0091 [.0059,.0129]
and reduced geometric agreement by 2.82 percentage points [−5.07,−1.16].
The genuine π0.5 command-error differences against visual holding were small
and their task intervals included zero for the geometric gate.

## End-to-end camera credit

Twelve source-only refinements start from the already-fitted compact cameras.
The actual normalized command cost of each possible second plan passes
through the original frozen gate, its causal hazards and the RGB convolution.
A matched control blocks that one downstream gradient while preserving the
same data, optimizer, latent preservation and teacher-logit losses.

On 40 target windows, the warm/blocked/credited geometric command errors
were .06513/.06524/.06521. The direct equivalents were .06673/.06625/.06654.
There is no consistent held-out cost improvement. Per-seed model choice,
costs, gradients and task-grouped uncertainty are preserved.

## Prospective placement study

The pure compact cameras failed the prespecified source eligibility criterion.
It required ≥80% exact agreement for each real motor head, ≤.003 excess mean
motor cost for each head, and ≥2× measured camera speed. Under the separate
sparse-study lock, the current-RGB innovation at seed 11 achieved 83.3% for
both heads on 54 source validation windows and 2.33× the dense camera speed. Selection occurred before new held-out scoring.

That sole candidate completed the matched full native comparison on the ten
long-horizon tasks, initialization 14. The three arms are the frozen geometric
gate, frozen direct gate and fixed eight. All call the same official
π0.5 generator with the same call-index noise as their dense references.
`native_deployment/protocol.json` seals all 30 historical reference records,
the original clocks, the one camera and the runtime. The runner preserves raw
command sequences, initial state and camera fingerprints, full first-proposal
parity, solver-state evidence, query counts, timings, and same-image dense
shadow decisions. Each dense reference and each accelerated arm succeeded on all ten tasks.

| Clock | Calls, candidate / dense | Candidate camera + clock | Dense camera + clock on same images | Candidate full control |
| --- | ---: | ---: | ---: | ---: |
| Geometric | 338 / 328 | 6.22 ms | 12.63 ms | 33.88 ms |
| Direct | 327 / 339 | 5.44 ms | 12.12 ms | 31.64 ms |
| Fixed eight | 345 / 345 | .20 ms | — | 26.21 ms |

The cheaper camera preserved 86.6% of geometric and 88.5% of direct cut decisions
when both paths saw the same rollout images. All 30 initial motor proposals
were byte-identical to their dense references. One of ten geometric trajectories,
two direct trajectories, and nine fixed-clock trajectories reproduced their
entire dense reference exactly. The original dense episodes had no full-control
timer. The dense timing column measures the dense camera and decision rule on
actual accelerated-rollout images. One initialization per task and ceiling
success leave the reliability of placement under harder starts unresolved.

## Inspect the evidence

The local archive is `/media/raghav/HardDrive1/ActionTokenisation/fast_surface/`.
Open `index.html` for actual exterior frames, rotatable common-PCA trajectories,
the real five-way public motor costs, matched timing data and full placement
replays. `fast_camera.pdf` is the publication figure.
`summary.json` contains the offline metrics and paired task intervals.
`native_summary.json` records the number of completed registered native trials
and the results for the full cohort.

Training entry points are `train_student.py`, `refine_cost.py`, and
`train_bridge.py`. Measurement and scoring use `benchmark.py`,
`score_student.py`, `audit_cache.py` and `score_bridge.py`. Rebuild the
local artifact with `visual_data.py` followed by `report.py`. All large data,
checkpoints and rendered outputs stay on RunPod or the HDD.

