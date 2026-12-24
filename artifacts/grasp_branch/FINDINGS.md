# When should the robot replace its plan?

The learned mixer combines past RGB, measured robot state, previous commands and the goal. A fixed turn operator reads the changing direction of the mixed state. To train it, we execute both possible actions from identical native simulator states. If reacquiring the mug succeeds and continuing fails, the mixer receives a gradient encouraging a larger turn than on trials where continuing is preferable. The physical simulator itself does not require gradients.

[Open the local interactive study](</media/raghav/HardDrive1/ActionTokenisation/grasp_branch/index.html>). It includes the architecture, physical fork images for all 48 matched goal-swap histories, a rotatable projection of the learned trajectories, and four detailed trial viewers. Dependencies and reproduction entry points are in the [prospective evaluation protocol](PROTOCOL.md) and [native simulator description](../../sim/grasp_branch/README.md).

## Single-mug recovery

We displaced the mug before the nominal approach in one LIBERO-90 scene. The 240 training, 64 validation and 96 test trials use disjoint sets of 30, 8 and 12 native base scenes. Each fork is replayed against a native-state and history digest. Scores below count successful placements among 96 held-out trials. Each adaptive row spends exactly 48 retries using an offline cohort ranking. The report also gives causal thresholds calibrated on validation.

| Gate | Target from simulator at decision | Target from camera at decision | Target from camera after release |
|---|---:|---:|---:|
| Always continue, 0 retries | 39 | 39 | 39 |
| Random, seeded | 49 | 49 | 56 |
| Finger aperture | 59 | 60 | 68 |
| INERTIA turn, no downstream credit | 45 | 41 | 51 |
| INERTIA turn, downstream credit | 62 | 63 | 69 |
| Raw DINO turn, downstream credit | 61 | 63 | 69 |
| Raw DINO free value gate | 64 | 62 | 71 |
| Always retry, 96 retries | 63 | 59 | 73 |
| Hindsight best branch per trial | 66 | 66 | 76 |

For the native-coordinate controller, credit improved the INERTIA turn by 17.7 percentage points (paired 95% bootstrap interval, clustered by scene, +11.5 to +25.0). With the after-release camera it improved by 18.8 points (+10.4 to +26.0). Looking again after the fingers had moved changed the controller’s physical capabilities. It rescued 20 of the static-camera controller’s always-retry failures and lost six of its successes. The always-retry improvement was 14.6 points (+5.2 to +24.0).

## Identical grasp, different instruction

We built a two-mug derivative of the LIBERO scene. Each of the 48 held-out mechanical histories appears once with a white-mug instruction and once with a red-mug instruction. Mug identity, physical slot and initially attempted slot are counterbalanced. Rows use thresholds fixed on validation. The interactive report includes equal-call comparisons and a per-history check of both instructions.

| Decision rule | Retry calls | Placed with camera target / 96 | Both goals placed / 48 |
|---|---:|---:|---:|
| Continue | 0 | 48 | 0 |
| Gripper, robot state and instruction, free gate | 48 | 72 | 24 |
| DINO turn | 48 | 96 | 48 |
| INERTIA turn | 48 | 96 | 48 |
| INERTIA free gate | 48 | 96 | 48 |
| Object-relative learned turn | 47 | 95 | 47 |
| RGB-to-turn, frozen tracker | 47 | 95 | 47 |
| RGB-to-turn, jointly trained tracker | 47 | 95 | 47 |
| RGB-to-free-gate, jointly trained tracker | 48 | 96 | 48 |
| Always reacquire instructed mug | 96 | 93 | 45 |

The visual geometric policies reversed their action on all 48 instruction pairs. The proprioceptive gate never reversed its action across the same pairs. This demonstrates contextual interpretation of a grasp in this instrument. Both visual backbones and both readouts can solve it. A separately trained joint RGB model delivered measurable branch-ranking gradients to its first convolution and heatmap head. Fine-tuning the tracker gave the geometric gate the same 95 placements as freezing it.

## Sensitivity to camera jitter

As a secondary diagnostic, we shifted each decision frame independently by up to three pixels horizontally and vertically, with two deterministic noise draws on the same held-out goal-swap trials. Thresholds, robot state, recovery target and native outcomes remained fixed. From a clean 48 calls and 96 placements, the INERTIA geometric policy moved to 78/79 calls and 92/93 placements. Raw DINO moved to 56/60 calls and 96/94 placements. Larger movement relative to the clean path can occur when the natural motion signal is small. Under this particular perturbation the current INERTIA checkpoint did not protect the policy from visual jitter.

We then trained a visual adapter and causal mixer together. The objective combines physical branch ranking with a penalty for changing a clean frame representation or its temporal difference under independent pixel jitter. The visual backbone is frozen. On two new ±3-pixel draws, the paired-view INERTIA gate solved 96/96 using 48 calls both times, with no decision changes from clean. An identical INERTIA adapter and mixer trained for the same number of clean-only updates solved 84/96 both times. Raw DINO with extra clean-only training already solved 96/96 on both draws. This supports learning robustness in the joint system without establishing an exclusive advantage for INERTIA.

We transferred the sealed models to 48 fresh layouts and evaluated both instructions with the learned motor controller. At ±3 pixels, the original INERTIA turn policy placed 95/96 with 80 retries. The clean-only trained version placed 85/96 with 46. The paired-view version placed 96/96 with 48, matching the paired-view DINO control at the same cost. At ±5 pixels, beyond the training range, both paired-view gates placed 95/96 with 47 retries. The original INERTIA gate placed 96/96 there but spent 90 retries. Comparing placement alone would miss most of the difference.

## Learned low-level actions

We replaced the post-grasp motion primitive with a model fitted to successful arm and gripper demonstrations. It learns temporal phases, goal-conditioned Cartesian references and closed-loop feedback. Two candidates tied at 22 successful validations out of 24. A prespecified tie-break selected the affine controller. Training used 69,240 executed expert commands. The visual target and supplied plate location guide execution, and the initial grasp remains scripted.

On 48 fresh physical layouts, the object-relative and jointly trained pixel turn gates each placed 95/96 instructed mugs with 47 retries. The same motor controller placed 72/96 with 48 retries allocated on alternating trials, 48/96 when always continuing, and 96/96 with 96 retries. The validation-tied neural-residual controller also placed 95/96 with the same 47 retries on the fresh layouts. The two high-level gates made identical decisions on each trial in this cohort. On the original layouts the two gates placed 94/96 with 47 retries. The alternating control tests which trials receive a retry. It does not provide an ACT comparison or test arbitrary chunk lengths.

## Four chances to retry

We evaluated 96 new perturbation trials at four causal lift steps, measuring 480 native endpoints. Changing the retry time changed success on 24 trials. Continuing placed 39 mugs, and the hindsight ceiling was 76. The transferred INERTIA geometric rule placed 56 with 45 retries. Applying those same retries to those same trials at lift step 5 placed 57. The one-placement difference corresponds to −1.0 percentage point, with paired scene-bootstrap interval −5.2 to +3.1. The evidence for selecting *which* trials to retry is stronger than the evidence for selecting *when*.

A second training run measured all five choices on each of 240 training trials, yielding 1,200 native returns. Backward induction compared the payoff from an immediate retry with waiting for another observation. On the reused 96-trial timing cohort, the learned stopping gate placed 64 with 54 calls. A step-8 gate with the same 54-call budget placed 70. Moving exactly the stopping gate’s chosen trials to step 8 placed 68, four more than the adaptive timing rule did (paired difference −4.2 points, interval −7.3 to −1.0). A separately trained geometric mixer placed 59 with 44 calls, and a matched free readout placed 60 with 47. The geometric mixer used all four decision times. With hindsight, perfect trial selection at fixed step 8 alone already solves 72/96. Perfect trial and time selection solves 76/96. This cohort has only four additional wins available from variable timing over the best fixed clock with perfect trial selection.

## What carries forward

The single-mug and matched-goal studies establish a concrete route for downstream credit to shape the geometry after the mixer. The close task still admits strong gripper-only decisions, and the goal-swap task reaches a ceiling with either visual backbone. Neither study shows an advantage over a full ACT policy. Both initially supply the nominal approach, the plate destination and the low-level plans. General variable-length action tokenization requires learning the actions on each side of the boundary and repeatedly choosing boundaries across tasks.

## Frozen transfer between recovery settings

We swapped policies trained on the single-mug miss and two-mug identity tasks, keeping the shared white-mug instruction and the target setting’s visual recovery controller. The comparison uses identical INERTIA inputs, native branch-ranking supervision and training-seed counts for the turn and free scalar readouts. These are retrospective lookups against recorded native forks. Only the source validation data determine the online decision thresholds.

| Training → evaluation | Equal retry calls | Geometric placements | Direct gate placements | Paired difference, 95% scene bootstrap |
|---|---:|---:|---:|---:|
| Single → twin, white goal | 24 | 37/48 | 41/48 | −8.3 pp [−20.8, +4.2] |
| Twin → single | 48 | 43/96 | 47/96 | −4.2 pp [−14.6, +5.2] |
| Single → single | 48 | 63/96 | 61/96 | +2.1 pp [−2.1, +6.2] |
| Twin → twin, white goal | 24 | 48/48 | 48/48 | 0 pp [0, 0] |

Exact-budget results rank the whole evaluation cohort. At the deployable source threshold, the twin-trained geometric policy made zero retries on the single-mug misses. Enforcing equal calls still left a gap to the direct gate. The two settings share a mug-to-plate objective, and the type of failure changes. Transfer to different task families remains unmeasured. Reproduce with [transfer_gate.py](transfer_gate.py) and the prepared study directory.
