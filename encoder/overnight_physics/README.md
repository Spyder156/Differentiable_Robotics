# Timestamped visual motion and native robot control

Open the offline study at `/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/camera/index.html`. The portable edition is `inertia-camera-study.zip` in the same directory. The live reader contains real exterior RGB, per-region feature maps, source-fitted PCA traces, rigid-material correspondences and paired simulator rollouts.

## Results

| Test | Paired result |
|---|---|
| Decode one of seven realized hand or jaw movements from exterior images | Original INERTIA v1c reached 61.8% and released DINOv2 reached 36.1% after eight controls. The paired gain was 25.7 percentage points [18.9, 32.9] across 20 instructions. Both used the same 17 × 32 projected width. |
| Add motion while preserving all original appearance coordinates | Appending the observed visual difference raised seven-way accuracy 3.9 points [0.6, 7.1] and reduced jaw error 2.08 mm [0.71, 3.69] on 48 fresh starts. |
| Train the actual final camera block on visible material motion | On 52 fresh recordings across 26 instructions, moving-surface prediction improved 0.25 px [0.16, 0.35] against the identically supervised frozen camera. Static-surface error increased 0.32 px. |
| Reach a photograph using the temporal camera | Original INERTIA finished 23.88 mm from 144 goals. The finite-displacement camera finished 24.04 mm, a paired change of +0.16 mm [−1.45, +1.92]. On the matched 48-goal three-seed subset the change was −0.33 mm [−2.96, +2.41]. |
| Choose actions by predicting their physical consequences | On 48 separately registered goals, ordinary attention with candidate-specific hand and finger forecasts reached 23.97 mm, versus 28.54 mm using the registered finite-displacement camera and mean-effect planner. The paired difference was −4.57 mm [−8.45, −1.12]. The finite-displacement forecast itself reached 27.30 mm. |

Intervals resample instructions with paired starts retained. Native reaching used four feedback decisions over 24 simulator controls. Other panels in the reader report actual object contact and grasp, command-switch timing, same-time camera jitter, hand versus aperture errors, and the corrected 10 Hz demonstration timebase. These measurements cover camera representations and low-level reaching. Full instruction completion requires a separate manipulation policy.

## What each model can see

| Study | Learned components | Available to the deployed camera | Independent measurement |
|---|---|---|---|
| Compact temporal state | A conventional time/space attention reader, multi-lag finite-displacement reader or second-order prediction/correction reader on frozen v1c | Current exterior frame, up to four previous exterior frames, timestamps and previously applied controls | Fresh demonstrations, unseen motion branches, physical touch/grasp, and camera-goal reaching |
| Material transport | Actual final INERTIA transformer block, original image heads and an action-conditioned dense motion field | Exterior RGB. A proposed command path and duration enter only a forecast | Native surface motion from depth, visibility and rigid transforms, held-out visual prediction and physical goal reaching |
| Product state | A separate motion coordinate with contiguous original appearance copied exactly | Same causal history as the compact temporal models. Literal finite difference and ordinary attention are equal-width controls | Fresh seven-way physical command identification and XYZ/jaw displacement under five additional diagonal or coupled commands |
| Forward control | Reuses the frozen visual world and physical-effect heads | Current/past exterior images, previous actions, target image and seven candidate commands | Four successive decisions and a measured 24-control native endpoint |
| Recorded time correction | Retrains the original, ordinary physically supervised attention, finite-displacement and observer arms with the original update budget | Same deployable observations | Identical source/calibration splits, source-trained physical readouts and paired fresh goals at initialization 45 |

The independent contact readout trains after the camera is frozen. It has 580 trajectories from 11 instructions including seven LIBERO-10 instructions. Its excluded-instruction panel contains 200 trajectories from four other instructions. This downstream readout split differs from the camera-pretraining split.

The original temporal fit and the later product-state diagnostic used sample index divided by 20 for historical demonstration images. LeRobot metadata specifies 10 fps. All 100 archived parquet samples verified locally have successive timestamps spaced by approximately 0.1 seconds. Source simulator action dwell is not established by the exported metadata. New native LIBERO controls run at 20 Hz. The corrected fit assigns each data source its own recorded timebase and preserves the earlier comparison.

The trained current-state camera never receives privileged physical state, current/future expert commands, phase names, object coordinates, task outcomes or future RGB. Some auxiliary training heads receive future visual/physical targets and explicitly proposed commands. Source calibration fits the observation readout and any decision thresholds. Native goal-reaching evaluates XYZ and jaw control. The separate regional ACT policy study evaluates complete instruction success.

## Files

- `streams.py`, `motion.py`, `data.py` and `fit.py` implement the compact encoder and common training program. `Stream.load(weight).update(cells, seconds, applied_since_last_observation)` returns a 17 × 32 causal state. Reset at the start of each physical episode. A 4 × 4 spatial grid follows the global token.
- `register_servo.py`, `servo_head.py`, `native.py` and `native_replication.py` freeze the source calibration, collect physical target images and run all four native decisions. `world_servo.py` uses the learned world prediction during action choice.
- `material_plan.py`, `material_capture.py`, `material_cache.py`, `material_model.py`, `material_fit.py` and `material_audit.py` implement the measured-material experiment. `material_attribution.py` isolates prediction-head supervision from updating the camera. `material_confirmation.py` registers a new 26-instruction confirmation set.
- `product_capture.py`, `product_model.py`, `product_train.py` and `product_score.py` implement and evaluate the exactly recoverable appearance/motion state.
- `raw_control.py` uses released DINOv2 with original weights and the same global/4 × 4 partition, source projection and physical readout budget. Its canonical output is `results/raw_control_aligned` with explicit FP32 acquisition and physical labels at ticks four and eight.
- `recorded_clock.py` performs the timestamp correction. `event_timing.py` and `event_null.py` distinguish changes in expert commands from prospective switch prediction. `observation_probe.py` measures actual passive native contacts, grasp, lift and object identity on independently acquired data.
- `summarise.py` and `supplement.py` calculate instruction-level paired estimates. Training seeds and repeated goals are averaged within an instruction before resampling instructions. Some evidence sets were previously observed in related studies and have their own provenance in the registrations.
- `present.py`, `figure_pipeline.py`, `display_traces.py`, `verify_page.py` and `package_reader.py` produce and verify the paper reader. `archive.py` checks exact native state/camera pairing, real action counts and every scientific archive byte.

## Storage and deployment

The study's dedicated cloud directory is `/workspace/nightcam`. The workstation HDD holds original assets under `/media/raghav/HardDrive1/ActionTokenisation` and all new unique observations under `overnight_physics/camera`. The full source and calibration rosters, checkpoint SHA-256 digests and versions of each training and evaluation protocol accompany the results. Large immutable trunk activations are reproducible from archived RGB and original camera weights. The canonical corpus includes 956 source demonstrations, 261 held-source calibration demonstrations, 97 familiar test demonstrations and 379 excluded-instruction demonstrations.

`stage.sh` and `worker.py` use the existing project GraphQL/SSH helper. `sync.sh` stages this source namespace only. `mirror.sh` and `complete_archive.sh` mirror records to the HDD and verify them. The original shared work pod is outside this study’s lifecycle.
