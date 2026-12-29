# Learning where to replan

The study asks two questions. Can an image encoder preserve physically meaningful change across time? Can task feedback shape a goal-conditioned visual path so its turns tell a robot when to request a new action sequence?

## Experimental arms

| Arm | Training signal | Physical comparison |
| --- | --- | --- |
| Camera | Finite displacement, integrated motion, camera readout and material correspondence | Held-out camera and object states, seven alternative applied motion sequences, actual native feedback |
| Grasp evidence | Outcomes of the same commanded motion under varied physical conditions | Named-object contact, sustained lift, later slip, recovery and full goals |
| Fixed-cadence ACT | Ordered motor commands, future measured state and ACT latent loss | Causal attention, revisable observed-window attention, memory, recurrence and registered camera controls |
| Frozen π0.5 | Matched early and late continuations from identical physical states | Full-dimensional visual turns, direct gates, fixed schedules, a blind schedule and a released flow comparator |
| Joint chunks | Expected ordered action loss over every allowed split | Fixed, direct, geometric, detached-credit and physical-prediction variants at equal planner calls |
| Free-running chunks | Exact marginalization over all legal segmentations, with an expected query budget | A boundary can occur at any eligible tick. Record realized queries and native success together |
| Strong ACT adaptation | Same free-running loss plus original ACT action, pose and latent losses | Begin from exactly the same source-selected 18k-update ACT in each fit seed. Verify the original motor commands before adaptation |
| Source intervention sampling | Actual downstream differences after a new motor proposal or continued execution | Compare uniformly selected training decisions to decision states with large full-sequence disagreement at equal label counts |
| Paired camera objectives | Same DINO weights, 96,000 sampled image triplets and 6,000 updates in both arms. Only the temporal straightening and pace losses change | Six trained motors, ten motor-unseen instructions, a full-space displacement readout and matched 2 ms solver images |
| Synchronized exterior and wrist cameras | Cross two encoder objectives with a real wrist view or an equal-width duplicate of the exterior view | Train all twelve ACTs on the same 171,996 source frames, robot states and ordered targets. Evaluate both sensors on identical layouts and at fixed ten-control cadence |
| Local visual derivatives | Estimate the full feature-space response to three world-space translation axes | Predict twenty held-out directions at multiple scales, recover their physical 3D offsets from one or two cameras and audit sensitivity to render density |
| Shared post-lift continuation | Freeze both learned encoder and motor pairs | Reapply the original commands, verify the physical and visual prefix, and exchange the receiving policy at the next normal replan after a measured lift |
| Physical-time mixer | Real elapsed time, duplicate-time invariance, ordered actions and feedback | Compare turns within a revised window and across the states actually emitted at successive control ticks |
| Plan-aware timing | Expected remaining ordered-command loss given the currently held motor plan | Compare a direct gate, full-space turn magnitude, expected turn direction and plan-blind controls |
| Long-instruction transfer | Two complementary five-instruction training folds with familiar-task rehearsal | Each of ten long instructions is evaluated twice, once with and once without its demonstrations, alongside an original ACT reference |
| Clock-only instruction transfer | Learn candidate timings on 15 instruction identities using the complete ordered error of a frozen ACT trained on all 30 | Test on the other 15 instructions with identical motors and matched phase-frequency draws. Swap the folds |
| Direct task credit for one cut | Re-run each start twice, changing one scheduled replan by four ticks. Fit full-space geometry or a direct gate from native goal differences on source instructions | Both potential terminal outcomes are physically observed on 240 pairs, so held-out stochastic policy value and the oracle ceiling can be evaluated directly |
| Optical sampling | Re-render each of 1,200 original physical states at 256, 448 and 896 pixels, preserve fractional RGB, and encode at fixed 224 resolution | Measure numeric state and native-image identity, feature turns, input-pixel turns, random projection and rounding on identical physical instants |
| Recoverable camera geometry | Fit a smooth invertible visual coordinate transform from within-episode physical observations, then train six ACTs | Compare bounded and wide transforms, the unchanged camera, full-coordinate inversion, effective change rank and complete native goals |

The frozen motor sees both cameras. Its learned clock sees exterior INERTIA features, measured robot state and fingers, the instruction, applied controls, elapsed time and the held proposal. The original ACT family uses exterior vision. Matched wrist-camera experiments add a second native camera to those actors. The later recovery tests use the entire exterior and wrist histories, measured fingers, or both modalities depending on the registered arm. Evaluator-only object state and goal predicates are collected separately.

The primary frozen-motor comparison has two calls per completed twelve controls. The joint block experiment chooses its second call among ticks 2, 4, 6, 8 and 10. The free-running policies use an explicit target for average planning cost. The standalone released motor runs its ten-command proposal to completion.

## Reading the evidence

The live reader is generated under `/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/reader/index.html`. Its films use actual camera samples and synchronized applied controls. Three-dimensional projections are display-only. The geometric cutter uses the full enriched vector.

Open the [research findings](RESULTS.md) for the whole-task results and their interpretation. The shorter internal handoff is available as `reader/morning-brief.html`. The portable reader archive is `robot-timing-study.zip` in the same HDD study directory. Extract it and open `index.html` to use the figures, films and score records offline.

The reader includes two interactive calibrations. In `two-camera-calibration.html` the exterior and wrist cameras view the same object translated along a chosen direction. In `long-instructions.html` the same layout runs with the task either included in or withheld from motor training. Both pages are self-contained and available in the portable archive.

The central scores are in `native_scores.json`. The camera, ACT, acquisition and timing workers also retain their own source and fit receipts, measurements and individual native rollouts. The held-out clock credit file compares both continuations from common native states. Task-level uncertainty resamples task identities. The isolated physical-readout and goal-completion metrics have separate denominators.

## Rebuilding the local reader

From the repository root, with the study archives on the project HDD:

```bash
H=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
OPENBLAS_NUM_THREADS=1 python artifacts/overnight_physics/architecture.py "$H"
python artifacts/overnight_physics/draw_observed_attention.py "$H"
python artifacts/overnight_physics/cold_acquisition.py "$H"
OPENBLAS_NUM_THREADS=1 python artifacts/overnight_physics/build_reader.py "$H"
python artifacts/overnight_physics/package.py "$H"
python artifacts/overnight_physics/check_bundle.py "$H/robot-timing-study.zip"
python -m http.server 8851 --bind 127.0.0.1 --directory "$H"
```

Open `http://127.0.0.1:8851/reader/`. The prepared HTML can also be opened directly from the HDD. `replay.py` exports synchronized native recordings in Rerun format and verifies their readability.
