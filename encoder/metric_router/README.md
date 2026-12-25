# The visual metric as the action-token boundary input

This study asks whether the nuisance-aware camera metric changes useful action decisions. A separately frozen single-camera action model always receives its original 256-dimensional task-conditioned camera surface. Only the timing router changes. It sees one external camera projected to 192 values, the instruction’s frozen CLIP embedding, measured end-effector and finger state, and the preceding applied motor command. The original motor surface never enters the timing router. The two camera representations reuse a single frozen DINO forward at each tick.

`fit_router.py` folds the three fitted linear camera transforms into one 13,056-to-192 matrix and bias. Its validation output agreed with the original multi-stage computation to within five millionths. The two timing families use the actual two-/four-lag turn in a learned recurrent state or one learned scalar from the same state. Each camera representation receives the same architecture, three seeds, 900 updates, source demonstrations and exact regret labels. Each condition makes exactly two destination calls per complete twenty ticks. At deployment the first call is at zero and the second is selected causally from five through fifteen.

## Evidence

| Boundary input and rule | Sustained normalized action MAE | Matched-duration schedule transplant | One-pixel launch change | Two-pixel launch change |
|---|---:|---:|---:|---:|
| Metric, geometry | .79887 | .79918 | 24.25% | 31.36% |
| PCA, geometry | .79925 | .79953 | 27.13% | 30.35% |
| Metric, direct | .80018 | .80001 | 4.91% | 7.75% |
| PCA, direct | .79945 | .79948 | 8.41% | 8.44% |

The complete replay covers 379 demonstrations and 101,469 frames of ten previously studied target tasks. Each head starts with the same frozen motor, whose fixed-ten-clock MAE is .79860. The geometric metric and PCA routers choose different second launches on 82.7% of complete blocks. Their paired task-macro action-error difference is −.00034 [−.00076,+.00011]. Removing the metric router’s camera history while retaining current physical state and instruction gives .80067 for geometric timing. The same-weight interval for using genuine vision versus masking is [−.00298,−.00086].

`evaluate_router.py` holds all observations and motor weights fixed, replays each router’s own complete command stream, and transplants cut ages across different demonstrations of the same target task. The donor schedule preserves the task-level cut-age distribution. It is a retrospective timing control. `shift_router.py` changes a single real image only on the router side, once at an eligible tick in a complete block. Each of 543 one-pixel and 525 two-pixel test pairs has the exact same camera, goal, state and action prehistory until its paired intervention. A reduced fraction of changed launches at one pixel persisted in both head types. The two-pixel comparison did not support a reduction. The substantial native task-success experiment and fresh physical metric checks are distinct endpoints.

## Artifacts and deployment

Double-click `metric_router/index.html` on the HDD. It synchronizes complete real camera episodes, train-fitted 3D paths before and after the causal mixer, the actual full-dimensional turn score, and both learned launch schedules. The shared motor view shows the identical motor input on both sides. The first two test demonstrations and router seed 11 were designated for display.

`MetricController(router_checkpoint, motor_checkpoint, projection_checkpoint)` returns normalized feedback actions. Provide the raw unsmoothed DINO vector as `raw_dino` in `step(z_motor, q, previous, raw_dino=raw)`. Call `.reset(task_id)` for a new episode. Four native seed-11 configurations were independently registered on the same device, at task indices 0/4 across the four LIBERO suites and initialization IDs 6/32. All four conditions passed 100-observation streaming-state and same-schedule action parity checks. The HDD archive stores `freeze.json`, `projection_parity.json`, the 12 source-calibrated router weights, both projections, complete per-episode records, paired intervals and the actual shift probes.
