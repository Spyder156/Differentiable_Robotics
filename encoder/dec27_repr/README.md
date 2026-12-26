# Regional memory for fixed-clock manipulation

The experiment asks whether a camera representation retains action-relevant
local information when the time of the next plan is already known. An
exterior camera, instruction embedding, measured robot state and available
command history inform a controller. At controls 0, 10, 20, … it predicts
a visual destination. Between launches it predicts each motor command from
the current state, the active destination residual and token age. Training
uses imitation loss plus a destination target from the last frame of each
ten-command block. Only the training target sees that future frame.

**Visual inputs.** Raw DINOv2 and its causal EMA (coefficient .25) have a
768-D global token and sixteen 768-D patch summaries. Original INERTIA v1c
has a 256-D global token and sixteen 128-D patch summaries from its own
backbone and heads. For each source, training-only PCA reduces the global
token and each local cell to 32 coordinates. Patch coordinates share one
basis across locations. Source PCA uses a deterministic quarter of the
source episodes, sampling every 24th frame.

**Matched architecture.** All 36 primary fits have a 96-D causal hidden state.
The pooled arm discards cell order. The spatial arm attends to individual
cells with learned positions. The transfer arm adds a separate temporal path:
current per-region motion queries four summaries of the preceding complete
ten-control block and writes their responses into the current appearance
tokens. This is a compact task-specific adaptation inspired by temporal
transfer attention. The motor's visual/destination width varies between 32
and 128 independently of its hidden width.

**Frozen parameters.** The main study uses the cached raw and original v1c
appearance streams. Their visual backbones and v1c global/grid heads are
frozen; the entire spatial mixer, temporal memory, recurrent controller and
destination/action heads are trained. No December 25 motor-specific pixel
adaptation weights enter these fits. The separate actual-RGB continuation
starts from original v1c and the corrected no-command-history motor, trains
the complete final transformer block, final LayerNorm and both projection
heads, and leaves the early eleven transformer blocks frozen.

## Held-out expert observations

The manifest contains 1,183 source training, 131 validation and 379
task-held-out expert demonstrations. Each primary model uses 500 source
updates, ten-command blocks, 32 histories per batch and seeds 11, 22, 33.
The following errors are mean absolute normalized command errors, with
equal task weights. The demonstrated previous command is a model input in
this initial readout.

| Camera | Pooled 128 | Spatial 128 | Transfer 128 | Transfer 32 |
| --- | ---: | ---: | ---: | ---: |
| DINOv2 | .10831 | .10992 | .11270 | .11511 |
| DINOv2 EMA | .11125 | .11198 | .11487 | .11658 |
| Original INERTIA | .12185 | .11769 | .11773 | .12167 |

Retaining locations improved INERTIA's error, spatial minus pooled
−.00416 [−.00575,−.00228]. Adding temporal transfer yielded +.00004
[−.00167,+.00165] against INERTIA spatial alone. For raw DINOv2, temporal
transfer increased error by .00278 [.00148,.00429]. Wider INERTIA transfer
reduced error by .00394 relative to width 32 [.00024,.00808]. Intervals
resample the ten held-out tasks and pair all three model seeds.

## Command-history exposure and the corrective panel

On the first held-out episode of each task, simply repeating the previous
expert command gave .0698 error. Raw transfer scored .1183 using that expert
history, and 1.4068 when the model supplied its own previous command. Measured
robot states and images still came from the expert in both cases.

The preregistered corrective training arms either remove the command channel
or run a differentiable 30-command unroll driven by the model's own previous
clipped motor command. Both use the same 500 source updates and optimizer
seeds as the original study. The physical rollout always supplies the newly
measured state and camera, and applies the actor's issued command. The
native fixed-ten reference uses the existing competent motor. Headline
expert-image scores and native success are separate endpoints.

| Fixed-ten model | Original fit, own commands | Fit without prior commands | Fit with own commands |
| --- | ---: | ---: | ---: |
| Raw DINOv2 pooled | 1.31068 | .64900 | .65469 |
| Raw DINOv2 transfer | 1.33500 | .65703 | .65849 |
| INERTIA transfer | 1.32178 | .64381 | .65664 |

These three-seed results cover all 379 complete held-out demonstration
histories, with the final incomplete ten-control block excluded. Both
corrections substantially reduce independently issued command error.
Removing the prior channel yields an INERTIA-minus-DINOv2 transfer
difference of −.01323 [−.03440,+.00628]. With self-fed training this
difference is −.00185 [−.02736,+.02466]. The lowest point error came from
INERTIA without the prior channel, but the camera comparison remains unresolved.

Across all 54 main and corrective checkpoints, changing every future camera
feature, measured state and expert command at seven intervention times had
zero effect on any earlier predicted command. The 378 checks straddle
ten-control block boundaries.

The actual-RGB continuation uses 120 source histories and 80 held-out
20-step histories. Over 60 matched updates, 7,714,432 visual parameters
plus the no-command-history controller were allowed to adapt. Frozen
visual continuation scored .65695, adapted .71492, giving a paired task
difference of +.05797 [.01366,.09644]. This single-seed, two-block pilot
compares these continuation settings. Full task success requires native
evaluation.

## Separating visual width, hidden width, and output cadence

With fixed visual width 128 and zero prior-command input, recurrent hidden
widths 48/96/192 yielded raw pooled errors .66387/.64900/.65179, raw transfer
.65825/.65703/.66155, and INERTIA transfer .65146/.64381/.62888. The INERTIA
difference for hidden width 192 versus 96 was −.01492 [−.02723,−.00343].
Across the 379 held-out episodes, the corrected width-96 INERTIA visual
trajectory still had median top-three mass .901 and effective dimension 2.22.
Raw transfer gave .623 and 5.97 on the same histories.

A separate experiment crosses the feature architecture and action rule.
The single-pass model sends one query from the current camera, measured state
and instruction into the current and nine previous frames of region/state
tokens. The two-stage control first attends within the current frame, then uses
a causal GRU. They have 270,964 and 271,059 trainable parameters respectively.
The dense decoder has no boundary, destination, elapsed token age or periodic
state reset. All its hidden transformations operate at every tick.

| Source model and output rule | DINOv2 | INERTIA |
| --- | ---: | ---: |
| Two stages, fixed ten | .67002 | .69133 |
| Two stages, dense | .66998 | .69920 |
| Single pass, fixed ten | .65291 | .66653 |
| Single pass, dense | .65991 | .70632 |
| Offline future-aware teacher, dense | .66261 | .70129 |
| Causal distilled student, dense | .65664 | .69295 |

Single-pass fixed timing improved on two-stage fixed timing with either raw
DINOv2 (−.01711 [−.03079,−.00339]) or INERTIA (−.02480 [−.04255,−.00516]).
Removing the destination from the single-pass INERTIA model increased error
by .03978 [.02430,.05519]. Imitation of a source-only lookahead teacher improved
the causal dense INERTIA student by .01337 [.00236,.02539]. Its raw-camera
counterpart improved by .00327 [−.00022,.00630]. The teacher sees the current
frame, five earlier and four later observations; no native actor receives this
lookahead. All 30 deployable checkpoints preserved their earlier actions under
future-observation replacement. Eligible streaming action predictions agreed
with batched inference within .000675 in standardized units.

## Native placements

All three panels use independently verified common initial simulator and
camera states within each start. These native conditions deploy seed 11.
Tasks 0 and 4 in the spatial, object, goal and LIBERO-10 suites are represented.

- Original command-history training, starts 3 and 28 (80 trajectories):
  all four new actors 0/16, historical fixed-ten anchor 6/16.
- Corrective training, starts 18 and 36 (112 trajectories): no-command
  raw pooled/raw transfer/INERTIA transfer 0/16, 2/16, 2/16. Self-fed
  training gave 2/16, 1/16, 1/16. The historical anchor placed 2/16.
- Hidden-width and unified models, start 29 (48 trajectories): two-stage
  fixed 1/8, two-stage dense 1/8, single-pass fixed 0/8, single-pass
  dense 1/8, corrected INERTIA with h192 2/8, historical anchor 3/8.
  The dense actors emitted a motor command on every tick and never made
  a destination call.

Every success in these panels occurred on a familiar motor task. The three
panels used different starts. These samples show successful closed-loop
motion for several corrected actors; they do not establish a native
advantage from the single pass, extra width or denser decisions.
Open `native.html` in the HDD archive to replay all 240 trajectories side
by side; summary counts are in `native.json`.

## Directly measuring the action value of a visual turn

The fork study crosses visual representation with a downstream two-mug
decision. It uses native terminal success from physically continuing or
retrying each instruction, trained by individual request-wise payoff MSE.
Thirty source layouts give 240 training requests. Eight separate source
layouts give 64 calibration requests. The evaluation has 192 goal requests
on 96 physical histories covering eight previously collected layouts. Each
history supplies both white and red instructions. The comparison was added
after this physical cohort existed. Three seeded readers learn either a
signed turn in a 2-D plane or a direct scalar benefit. Raw DINOv2 recovers
every frozen standalone reference score exactly across all six seeds/heads.

| Frozen input | Geometry: success / calls at source threshold | Direct: success / calls at source threshold | Geometry / direct successes with 96 calls |
| --- | ---: | ---: | ---: |
| Raw DINOv2 | 152 / 89 | 158 / 94 | 159 / 160 |
| Causal EMA DINOv2 | 165 / 101 | 160 / 96 | 160 / 160 |
| Original INERTIA v1c | 151 / 88 | 171 / 108 | 159 / 159 |

A half budget uses 32 calls in each of the nominal, wide, and offset
conditions. At this budget 160 successes is the oracle ceiling. Offset
continuations all failed, and all 64 requested retries could place the
instructed mug. Different independent thresholds therefore change both the
calls and placements substantially. The EMA processes all 32 available
frames from the first observation, then presents the same sixteen sampled
frames as the other readers. Translating only the camera one native pixel
per frame, identically for both instructions, changed the exact-budget
ensemble counts by at most one success. Independent-threshold INERTIA
geometry changed from 151 to 145.

A same-checkpoint secondary intervention isolates the conditioning. Swapping
only the requested color reduces every reader to 96–97 successes at 96 calls.
Replacing the camera stream with its source mean yields 128 for all six.
Repeating only the first camera observation reduces INERTIA geometry from
159 to 144, whereas INERTIA direct stays at 159. The corresponding frozen
raw geometry/direct results move to 150/152, and EMA to 146/151. The same
recorded physical branch payoffs are used throughout.

A supplementary seed-11 matched continuation allowed actual pixel-derived
payoff gradients to train all final-block, final-LayerNorm and regional
head parameters of v1c alongside the reader for 48 source updates. At 96
matched calls, frozen-to-adapted geometry changed from 159 to 135 placements
(−12.5 percentage points, paired layout interval −16.7 to −8.3). Direct
changed from 158 to 143 (−7.8 points, interval −10.9 to −4.7). Earlier
layers and the unused global-token head remained frozen. This setting was
data-limited; it does not establish the effect of scaling visual fine-tuning.

`fork_features.py`, `fork_fit.py`, `fork_pixel.py` and `fork_report.py`
reconstruct the data, model comparisons and camera/decision viewer. See
`fork.html` for all scenes, both instructions, spatial attention, signed
2-D trajectories and actual counterfactual terminal images.

## Reproduction

Use `prepare.py`, then `fit.py fit`, `fit.py test`, `audit.py` and
`summarize.py`. The corrected panel uses `correct.py fit`, `correct.py test`,
`correct_audit.py` and `correct_summary.py`; `pixel.py` runs the separate
visual continuation. `runtime.py` and `corrected_runtime.py` expose the
native per-control interfaces. `export_example.py` and `report.py` build
the source-PCA trajectory viewer and printable figure.

Archives including hashes, per-episode outcomes, models, `index.html` and
`representation.pdf` are under
`/media/raghav/HardDrive1/ActionTokenisation/dec27_repr/`.

