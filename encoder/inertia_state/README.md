# Causal visual state and physical-event sensitivity

The model estimates a persistent scene state and a motion innovation from one external camera. Training uses physical and motor labels from demonstrations. At inference the only inputs are the current image and the state retained from earlier images. A frozen DINOv2 backbone and a source-trained PCA transform produce the 192-dimensional observation. The estimator learns per-channel gains for visual velocity and position. A separate 64-dimensional innovation reads the gap between the predicted and observed features. Training includes true translated camera images, source-only motor and proprioceptive targets, and local physically matched reconstruction.

## Representation study

`state_train.py` trains three independent models on 1,183 source demonstrations and calibrates a fixed EMA to each posterior’s validation RMS speed. The closest EMA coefficient was .52 for every seed. The state is equivalent in streaming and parallel scan inference to within .00076 in the archived validation check. `state_readout.py` fits matched motor and held-color readouts before held-out scoring. `state_evaluate.py` tests 379 complete demonstrations from ten held-out tasks and separately the 48-history color test. The end-to-end causal inputs are visual. Task instructions are additional inputs only to the separate motor probe. `balanced_readout.py` and `balanced_score.py` test an independent readout with 32 training PCA coordinates allocated to each component.

| Representation | Median full-space turn | Episode top-three variance | 1-pixel displacement / natural step | Action MAE | Held color |
|---|---:|---:|---:|---:|---:|
| Raw 192D projection | 101.9° | 58.2% | 1.04 | .750 | 48/48 |
| Fixed EMA, α=.25 | 56.0° | 67.2% | .90 | .730 | 47/48 |
| Speed-matched EMA, α=.52 | 75.6° | 62.3% | 1.04 | .713 | 48/48 |
| Learned posterior | 72.6° | 62.6% | .96 | .749 | 48/48 |
| Learned innovation | 85.6° | 60.5% | 1.02 | .741 | 41.7/48 |
| Joint state | 72.8° | 62.6% | .96 | .726 | 48/48 |
| Earlier INERTIA v1c | 39.6° | 95.8% | .75 | .732 | 48/48 |

The joint state reduced the typical angle by 2.65° against the speed-matched EMA, with a ten-task paired interval of [1.99°, 3.24°]. Task-macro command error changed by +.0128 [−.0079, +.0351]. Explicitly reserving half the motor-probe inputs for innovation worsened action MAE to .768. Independent probes use learned inputs and training-only feature projections, so the table characterizes representation and readout jointly.

## Native physical study

`physical_events.py` records all 32 planned scene/init pairs from task indices 0 and 4 in LIBERO spatial, object, goal and 10. Native starts 6/26 supply sixteen calibration scenes. Starts 17/44 supply sixteen evaluation scenes. Each start provides a thirteen-image common prefix followed by eight native hold, jaw-close or small lateral-translation commands. All branches independently reproduce the simulator/solver/controller fingerprint, RGB prefix, and measured robot trajectory. A separate nuisance condition shifts the actual stationary camera stream by one 224-resolution pixel in four cardinal directions.

`physical_score.py` compares full-vector displacement under physical intervention with the median displacement from the four camera shifts. It fits a fixed-penalty, class-balanced linear classifier on calibration image differences and freezes its weights before scoring held-out starts. `event_summary.py` resamples paired task clusters. `event_display.py` builds a fully local `index.html` showing every native evaluation scene, camera crop, and frame difference. The full artifact lives in the `inertia_state` HDD folder.

At the eighth tick the median jaw-aperture difference was 57.18 mm and arm displacement 4.49 mm. Raw DINO’s median arm-to-camera-shift response was .60. INERTIA v1c reached 1.27, with paired task-macro difference +.797 [.429, 1.227]. Three-way balanced classification was .767 for raw DINO and .871 for INERTIA v1c. The paired task-cluster interval for that gain was [−.004, +.204]. Each scene supplies five stationary views, one jaw and one translation. Estimates use sixteen independent init/task pairs nested in eight task groups. These data reflect visible free-motion events; grasp contact and task success are evaluated separately.

## Reproducing

Use the same prepared RunPod and original `inertia_relations` study. Add the `inertia_state/code`, `inertia_relations/code`, `multichunk/code` and `encoder` directories to `PYTHONPATH`. Run `state_train.py PREVIOUS ROOT`, `state_readout.py PREVIOUS ROOT` and `state_evaluate.py PREVIOUS ROOT`. For the event study, stage the project's `sim_client.py` and `sim_server.py` alongside these files, then run `physical_events.py ROOT/physical`, `physical_score.py PREVIOUS ROOT` and `event_summary.py ROOT`. The scorer uses the `Features` implementation from `probe/grasp_state.py`. `event_display.py ROOT ROOT/code/events.html` generates the shareable artifact. The archive includes the training and probe freezes, all learned weights, per-episode output and the physical-branch fingerprints.
