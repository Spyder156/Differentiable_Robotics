# Exterior-only action representations with privileged wrist supervision

The external camera and wrist camera record the same expert step from different
viewpoints. We tested whether synchronized wrist supervision teaches an exterior
camera to preserve action-relevant change while ignoring small camera translations.
The camera encoder takes one exterior RGB frame at deployment. The wrist image,
commands and measured robot state appear in representation training only.

## Model and controls

- A DINOv2-base prefix supplies 257 patch/class tokens. The entire final transformer
  block, its normalization and a residual feature head are trainable, totaling
  7,239,360 parameters. The output contains 64 class-token coordinates and
  16 × 8 patch-indexed coordinates. A frozen projection of the original model
  supplies the semantic teacher.
- All three variants use identical native action/state-change regression, DINO
  feature preservation and synthetic camera-translation losses. Synchronized
  wrist training matches exocentric features to wrist features across the same
  interval. A temporal contrastive term matches their changes. The single-view
  control uses a translated exterior image for that target. The shuffled-wrist
  control uses the other progress half of the same expert episode.
- Each variant fits three seeds for 500 updates. The common validation objective
  chooses between 250 and 500. Representation training uses 1,060 episodes from
  27 tasks, with 6,360 distinct frame timestamps each carrying both views. Fourteen
  episodes from three other source tasks select checkpoints. The small validation
  set limits checkpoint selection precision.
- The independent action probe uses 1,183 source training and 131 validation
  episodes, then 379 episodes from ten withheld tasks (101,469 frames).
  Every representation receives the same causal action readout with a frozen
  goal embedding and 64 source-fitted visual PCA coordinates.

## Results

| Encoder | Held-out action error ↓ | Gripper agreement | PC1–3 variance | Median turn | Native jaw / 1 px | Native arm / 1 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw DINO | .7257 | 56.7% | 64.8% | 101.7° | .629 | .590 |
| Original INERTIA v1c | .7324 | 54.4% | 95.8% | 39.6° | .614 | 1.107 |
| Unmodified DINO, 192-D | .7086 | 46.2% | 61.0% | 102.6° | .846 | .752 |
| Single-view training | .6907 | 52.1% | 63.7% | 102.2° | .900 | .776 |
| Synchronized wrist training | .6993 | 54.3% | 63.9% | 102.2° | .870 | .758 |
| Time-shuffled wrist training | .6801 | 58.8% | 63.5% | 102.2° | .875 | .748 |

The fresh physical assay covers 16 initializations across eight task settings
and four LIBERO suites. All branches reproduce the exact same simulator state,
prehistory images and proprioception before the arm moves. At the eighth command,
the denominator is the median latent distance caused by four cardinal one-pixel
translations of the held image. The measured jaw and arm outcomes describe
visible motion in simulation.

The synchronized-minus-single task-paired differences in that assay were
−0.022 [−0.032, −0.011] for jaw/shift and −0.011 [−0.020, −0.002] for arm/shift.
The three-class balanced event decoder achieved 74.3% vs 72.9%, with its paired
difference spanning zero. The separate, source-trained global metric reached
1.040 for jaw/shift and .880 for arm/shift on these scenes. The matched training
controls are the more direct test of wrist synchrony.

On the action probe, synchronized wrist minus single-view error was +.0081
[−.0088,+.0237] across tasks. The relative gripper agreement improved 2.52
percentage points [.99,4.25], though time-shuffled supervision achieved the
highest absolute agreement. Rank and identity were preserved. None of these
three variants produced the smooth within-episode trajectory of v1c.

## Placement through a frozen learned motor

A goal-free ridge classifier identifies the currently held mug from camera
features. Its decision to continue or reacquire depends on the requested mug.
All models classified the original 48/48 held objects correctly. Each spent
exactly 48 refreshes among 96 goal trials. Branches were replayed against all
precomputed, fingerprint-verified native outcomes of the same affine learned
controller and pixel-localized retry targets. Across these previously examined
motor cohorts, every encoder achieved 95/96 and 96/96 respectively. A
scene-independent alternating rule scored 71/96 and 72/96. This task shows
successful task-conditioned use of the representation at a ceiling shared by
the original DINO projection and every training variant.

## Reproduce and inspect

The trained package and illustrated browser report are archived at
`/media/raghav/HardDrive1/ActionTokenisation/inertia_multiview/`.
Open `index.html` to compare three actual synchronized expert recordings,
scrub every fresh native fork, and inspect all three patch-indexed change maps.
The publication figure is `paired_camera.pdf`. Study data and checkpoints
stay outside Git.

1. Run `train_views.py` on the prepared data, then `encode_views.py`.
2. Run `probe_views.py fit`, then `probe_views.py evaluate`.
3. Run `native_views.py` after the camera lock. The physical ridge readout
   freezes before fresh native forks are collected. Prior native cohorts are
   reported separately.
4. Run `twin_motor.py` to seal the decisions and replay the frozen motor. Run
   `figure_views.py` to rebuild the standalone illustration and browser page.

The comparisons reuse local modules from `inertia_relations`, `inertia_state`,
`inertia_metric`, `multichunk`, and the existing LIBERO deployment. Full per-seed
data, exact source frame IDs, calibration receipts, fork fingerprints and
checkpoint hashes accompany the report.

