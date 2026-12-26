# Learning when a manipulation has changed

The project asks whether a causal, goal-conditioned representation of ongoing motion can carry its own replanning signal. The mixer learns the trajectory. A signed change between successive latent directions supplies a decision score. A direct gate with comparable inputs and a frozen fixed-duration policy are the scientific controls.

## What the placement return taught the mixer

In the two-mug instrument, each physical approach is executed once per alternative. Continue, retry for white, and retry for red share a verified initial simulator state. The actual placement predicates determine a separate return for each instruction. The reader receives sixteen external-camera observations, measured finger and arm state, previous commands and a binary target-color cue. After the reader selects retry, a scripted executor receives that mug's position. Camera and state are identical for the two goal cues.

The strict experiment trains each request independently by regressing on the gain in terminal success from retrying. It supplies no turn annotation or cross-episode alignment loss. The signed head reads the oriented change in two consecutive unit directions in a learned plane. The direct comparison reads a scalar from its recurrent state.

| Fresh condition | Independent signed decision | Independent direct decision | Always continue | Always retry |
|---|---:|---:|---:|---:|
| Ordinary approach | 64/64, 32 retries | 64/64, 32 retries | 32/64 | 64/64 |
| Mugs spaced 4 cm farther apart | 64/64, 33 retries | 64/64, 32 retries | 32/64 | 64/64 |
| Grasp misses both mugs | 24/64, 24 retries | 30/64, 30 retries | 0/64 | 64/64 |

This prospective test used eight fresh layout seeds crossed with four side/color arrangements. The first two rows establish that downstream return can teach signed geometry to recognize the wrong object. In the empty-hand row every goal needed a retry. An evaluation that forces one retry across two goals gives 32/64 regardless of the reader. An independent threshold exposes that failure.

The next study added 80 physically perturbed source prefixes, with both successful and unsuccessful grasps, plus 32 calibration prefixes. A control repeated the matching nominal training examples. Both arms used equally many updates and the same varied validation experience. Scores below are on eight further layouts, including two directions or magnitudes outside training. The threshold maximizes source validation success minus 0.25 per retry.

| Training experiences | Signed solves / retries | Direct solves / retries |
|---|---:|---:|
| Nominal repeats | 189/192 · 167 | 159/192 · 133 |
| Varied native outcomes | 191/192 · 164 | 189/192 · 157 |

At a common, uncalibrated retry-benefit cutoff of 0.25, the expanded signed model achieved 190/192 with 162 retries and the expanded direct model 192/192 with 164 retries. Fewer calls, more solved goals and price-adjusted utility are distinct endpoints. At the validation-selected threshold the direct model reached the ceiling attainable with its particular 157 retries. A broader transfer advantage remains unestablished.

## What helped the rest of the system

| Question | Evidence | Interpretation |
|---|---|---|
| Does a larger recurrent state help INERTIA? | On 379 held-out demonstrations, widths 48, 96 and 192 gave .6515, .6438 and .6289 normalized command MAE. At width 192 the motor placed 2/8, against 3/8 for its matched historical reference. | Width helped prediction. A closed-loop placement gain remains unresolved. |
| Does fusion belong in one causal mixer? | At approximately 271k parameters, single-pass fusion reduced fixed-ten error from .6700 to .6529 for DINO and .6913 to .6665 for INERTIA. Three seeds per condition. The INERTIA one-pass fixed motor placed 0/8 and two-stage fixed placed 1/8. | A causal representation gain in replay did not translate to better physical task success on this small panel. |
| Can we remove the chunk altogether? | One-pass INERTIA with dense actions scored .7063, versus .6665 with a held destination. In the simulator the dense version placed 1/8. A future-aware teacher improved the strictly causal dense student's command error by .0134. | Retain the dense action policy as a control. |
| Was the short-budget motor undertrained? | On eight new simulator starts and two model seeds, increasing updates from 1,800 to 9,000 changed fixed-ten ACT from 2/16 to 10/16 and the hybrid from 1/16 to 7/16. The temporal ensembles went from 2/16 to 9/16 and 2/16 to 10/16. Destination-only remained 0/16. | Undertraining materially affected the sequence policies. ACT and hybrid traded places depending on the execution schedule. |
| Did the hybrid gain because of its movement token? | In the longer-trained hybrid, zeroing the destination changed the initial translational command by median L2 .165. The true and zeroed versions each placed 7/16 under fixed-ten and 10/16 under temporal ensembling, with two wins and two losses for each comparison. | The token influences control. The measured average placement benefit was zero on these starts. |
| Is the camera representation the decisive factor in the grasp result? | With 96 total retries, raw DINO, causal EMA, and original INERTIA reached 159, 160 and 159 placements for signed geometry and 160, 160 and 159 for direct decisions. Feasible ceiling 160/192. | The choice of frozen encoder did not separate the readers here. Adapting the last INERTIA block on the small payoff dataset reduced signed placements from 159 to 135 at the same budget. |
| Does signed geometry need fewer layouts? | At 1, 3, 10 and 30 training layouts, signed scored 51.3, 54.0, 61.0 and 64.0 of 64 ordinary requests on average across three single-seed models. Direct scored 58.3, 60.7, 64.0 and 64.0. All budgets shared two source calibration layouts. | The direct reader learned this instrument faster. Scores use independent deployment thresholds. |

The envelope of evidence is simulation. The two-mug study uses an explicit color instruction and a position-aware retry skill. Policy benchmarks preserve simulator cameras and measured proprioception. The word “smooth” refers to measured sensitivity along sampled trajectories and does not establish mathematical differentiability of a physical scene.

## Full-task transfer with a released motor

All 144 native episodes finished. Twelve LIBERO-90 instructions excluded from fitting the timing policies were evaluated at two new initial states each. The twelve texts had appeared in earlier evaluation work. The frozen released π0.5 motor received two calls per complete 16 controls under every timing policy. Starting cameras, robot states and the first sixteen issued commands matched exactly.

| Refresh policy | Completed goals | Calls / 100 controls |
|---|---:|---:|
| Signed latent change with current plan | 4/24 | 12.51 |
| Direct gate with current plan | 4/24 | 12.52 |
| Fixed eight | 4/24 | 12.51 |
| Turn magnitude with current plan | 3/24 | 12.51 |
| Signed decision delayed by a complete block | 3/24 | 12.51 |
| Signed latent change with plan hidden | 4/24 | 12.52 |

Signed, direct and fixed timing solved exactly the same four starts. The signed controller chose 143 early refreshes and 379 late ones, while the direct gate chose 65 early and 468 late ones. Their different decisions therefore had no observed difference in binary completion on this panel. All observed matched differences against fixed and direct are zero, making their empirical paired bootstrap intervals degenerate. New independent tasks would be needed to establish equivalence. The released motor's full pretraining exposure is unknown.

On one fresh matched start on a NVIDIA GeForce RTX 4090, the warm fixed-eight policy averaged 24.5 ms per control, and the warm signed policy averaged 30.0 ms. Each issued eight motor calls across 64 timed controls. These times include observation and policy inference and exclude the separately measured simulator step.

## Evidence

The [interactive research page](/media/raghav/HardDrive1/ActionTokenisation/dec27-research.html) links the primary results, paired interventions, camera replays and per-layout ledgers. The [offline packet](/media/raghav/HardDrive1/ActionTokenisation/dec27-evidence.zip) opens at `index.html` after extraction. The [original studies](STUDY_STATUS.md) include the broader 144-start held-out instruction test and the earlier outcome-credit control.
