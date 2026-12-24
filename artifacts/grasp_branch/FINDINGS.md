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

## Four chances to retry

We evaluated 96 new perturbation trials at four causal lift steps, measuring 480 native endpoints. Changing the retry time changed success on 24 trials. Continuing placed 39 mugs, and the hindsight ceiling was 76. The transferred INERTIA geometric rule placed 56 with 45 retries. Applying those same retries to those same trials at lift step 5 placed 57. The one-placement difference corresponds to −1.0 percentage point, with paired scene-bootstrap interval −5.2 to +3.1. The evidence for selecting *which* trials to retry is stronger than the evidence for selecting *when*.

## What carries forward

The single-mug and matched-goal studies establish a concrete route for downstream credit to shape the geometry after the mixer. The close task still admits strong gripper-only decisions, and the goal-swap task reaches a ceiling with either visual backbone. Neither study shows an advantage over a full ACT policy. Both initially supply the nominal approach, the plate destination and the low-level plans. General variable-length action tokenization requires learning the actions on each side of the boundary and repeatedly choosing boundaries across tasks.
