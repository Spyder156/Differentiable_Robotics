# Temporal straightening before robot action mixing

This directory learns a visual representation of an exterior camera frame. The encoder receives a scene token and sixteen image-region tokens. Their ordering remains fixed throughout training. A separate action-conditioned recurrent model predicts three future visual states using four observed images and the measured commands between them. The image encoder never receives the goal, robot coordinates, a previous motor output or a future image.

## Two independently testable questions

1. Does the image representation become straighter while retaining scene and interaction information?
2. Can a model predict the consequences of different commands accurately enough to choose an action from a goal image?

Adjacent-velocity straightening follows Wang and colleagues. For successive scene-token differences (v_1,v_2), the penalty is one minus their signed cosine similarity. The control uses the same prediction loss with zero straightening weight. The guarded extension matches source-DINO scene and velocity covariance; the published baseline remains available with its original mild guard. A regional alternative allows the predictor to transfer feature content between 4×4 image locations. Its control mixes the same number of candidate feature banks within each location. [Temporal Straightening for Latent Planning](https://proceedings.mlr.press/v306/wang26n.html)

## Source and physical evaluations

The registered source split has 1,183 training demonstrations over 30 LIBERO instructions, 131 source-validation demonstrations, and 379 demonstrations over ten excluded LIBERO-10 instructions. Source PCA is fitted separately for the scene and regional features. The first training study uses 6,000 batches per seed and condition. It compares compact residual and larger spatial-attention encoders, three seeds, covariance guards and matched prediction controls. The pixel study continues the final DINO transformer block on real 224×224 images, with three matched seeds and source-only initialization. The source program also includes a frozen-image control and a frozen INERTIA v1c baseline.

The initial native assay gives the world one of three actual eight-step endpoint images. It chooses a sequence using only the shared visual history and specified candidate commands. Success means it chose the actual native branch that produced the supplied goal. Physical end-effector/jaw error measures the effect of a wrong choice. A separate source-calibrated classifier distinguishes actuation from true one-pixel translations on the same images.

The counterfactual study runs seven native action alternatives from one shared state on 240 source-task starts, 60 familiar validation starts and 30 starts from task-excluded instructions. Images, controller state and recorded history must match before branches separate. Every future frame is physically generated. Held-out task selection and actor training are separate. Terminal task placement is evaluated by the policy and recovery teams.

## Streaming inference

Copy a frozen checkpoint and the original source-fitted projections alongside the modules. Add this source directory to your import path.

```python
from straight_runtime import VisualStream

camera = VisualStream("small_straight_11.pt", "projections.npz", device="cuda")
visual = camera.from_raw(raw_dino)   # [..., 13056] -> [..., 17, 32]
visual = camera.from_cells(cells)    # [..., 17, 32] -> [..., 17, 32]
```

The DINO input concatenates the 768-dimensional class token and 16 spatially pooled 768-dimensional patch vectors. The INERTIA control accepts a 256-dimensional scene vector plus 16×128 patch values using `source="inertia"` and no checkpoint. The larger model also exposes its full 17×96 native result through `native=True`. The common width-32 readout uses the corresponding first 32 trained coordinates. Per-episode caches store `z[T,17,32]` as half precision, with one source-checkpoint and file digest per entry in the manifest.

A pixel continuation requires a locally available unmodified DINOv2-base snapshot. Load `PixelCamera(backbone_dir, projections).cuda().load_continuation(checkpoint)`, call `.from_rgb(uint8_batch)` with correctly oriented 224×224 RGB, and pass the output to the downstream mixer. The final block and layernorm are restored only for the adapted condition. The implementation normalizes RGB using ImageNet statistics; scaling or rotating the image in a different convention changes the result.

## Native versus whitened geometry

Scaling each visual coordinate to unit source variance changes the Euclidean angles of successive differences. On the same 379 held-out demonstrations, the original v1c whole-vector bend is 40.6°. Its 17 × 32 retained principal coordinates give 33.5° before whitening and 97.8° after whitening. DINO gives 98.7° and 99.9° on those two retained-coordinate metrics. The actor consumes the whitened representation. A cutter can use the exact native retained metric while the controller continues to consume every whitened coordinate.

```python
from metric_runtime import inverse_whitening, native_turn

scales = inverse_whitening("projections.npz", "inertia", device="cuda")
turn = native_turn(whitened_camera_sequence, scales)
```

The sixteen patch cells share a scale vector. The scene cell has its own vector. For half-precision whitened input, use float32 multiplication before distances. The global scalar used for unit overall RMS leaves every angle intact. The native update and the same-weight distance transplant are evaluated by `metric_world.py` and `metric_plan.py`, alongside the unmodified whitened reference.

## Reproduction entry points

| Study | Entry point | Receipt or result |
|---|---|---|
| Small and spatial-attention JEPA | `train.py`, `guarded.py` | `{models,guarded/models}/*.json` |
| Regional transport and matched same-site world | `transport.py` | `transport/models/*.json` |
| Raw DINO, EMA and v1c predictive controls | `fixed_world.py` | `fixed_world/models/*.json` |
| Final-layer pixel continuation | `pixel_cache.py`, `pixel_fit.py`, `pixel_holdout.py` | `pixel/{windows,training}.json`, `pixel/holdout/` |
| Independent camera, dynamics and physical probes | `probes.py`, `world_audit.py`, `physical_readout.py` | `probes/`, `world_audit/`, `assay/` |
| New native action alternatives | `counterfactual_capture.py`, `counterfactual_features.py`, `counterfactual_fit.py` | `counterfactual/{protocol,models_frozen,novel}.json` |
| New two-action goal images | `composition_capture.py`, `composition_score.py` | `composition/{protocol,score_lock,results}.json` |
| Standalone interactive evidence | `example_data.py`, `build_viewer.py`, `verify_viewer.py` | `index.html`, `viewer-qa.json` |

Per-model confidence intervals average model seeds before bootstrapping task means, retaining all paired start states. Multiple views and goals from one scene share its physical starting state. All relative forecast scores use a same-representation persistence denominator. The holdout is new to each fitted model, while its LIBERO tasks have been studied in prior project work. Native coordinates and future labels are restricted to scoring and defined source supervision.


## Physical planning and the action policy

The short-horizon planning reference retrieves the 16 nearest source starting views (validation selected) and averages the measured command effects. Compare it with a learned world using the exact same native target and achieved camera. The single-command study asks seven goal questions per starting scene. The two-command test enumerates 49 physically executed sequences and scores the 42 sequences made of distinct commands. The feedback experiment checks both suffix planners at the same call budget and changes only their access to the measured midpoint. The archive contains the camera, jaws and end-effector measurements from each branch.

The separate ACT continuation starts with the tested straightened seed-11 camera and the competent fixed-horizon ACT from the policy study. The independent visual-world predictor uses four camera observations and the intervening applied actions. The frame-local vision encoder sees only the current image. The ACT receives six camera-plus-robot observations at each planner call. Its field for previous action always uses the actually executed robot command at deployment. Model-to-model comparisons on expert data are explicitly teacher-forced. The action loss evaluates every eligible replan phase against a genuine 20-command expert block. The frozen-camera, trainable-camera and stopped-boundary arms retain identical candidate menus and one compulsory first plan per block. The stopped-credit arm blocks only the boundary derivative upstream of the mixed state; motor imitation still trains those parameters. One actor initialization is used for the seven exported ACT variants.

| Study | Source | Archive output |
|---|---|---|
| Matched physical planning and retrieved-effect controls | `effect_templates.py`, `feedback_score.py`, `feedback_templates.py` | `counterfactual/templates/`, `feedback/{summary,template}.json` |
| Actual DINO-to-action adaptation and routing credit | `pixel_action.py` | `pixel_actor/{protocol,freeze,summary}.json` |
| Physical reconstructions from exactly matched initial conditions | `pixel_actor_native.py`, `verify_pixel_native.py`, `pixel_actor_results.py` | `pixel_actor/native/<variant>/<schedule>/` |
| Published visual evidence | `planning_figure.py`, `whitening_figure.py`, `paper_figure.py` | `two_command_planning.pdf`, `whitening_changes_geometry.pdf`, `heldout_trajectory.pdf`, `index.html` |

The image-resolution input, the source PCA metric and the downstream controller receive separate measurements. The native action policy compares direct, geometric and fixed boundaries on matched initial states. Every complete 20-control block has exactly two planner calls. Task-level uncertainty from six familiar or two excluded native tasks is descriptive; the smaller panel supports much less precision than the independent expert-action corpus.

The original training, feature export and native inference precision are documented in [the precision trace](PRECISION.md). The stationary camera assay uses an analytic subpixel image translation. The independently registered follow-up executes all seven commands from each of 40 fresh starts, evaluates two measured horizons and crosses source and deployment precision in both directions.

### Native closed-loop goal-image reaching

The frozen original FP32 cameras and previously calibrated source motor responses are deployed by `closed_reach.py`. The physical reset, four-update policy, source fit and 22-instruction test panel are declared by `closed_reach_protocol.py`. The HDD folder `dec28_straight/closed_reach` contains the complete standalone `index.html`, verified goal and command records, paired intervals in `results.json`, and every camera-only visual tangent in `geometry/display.json`. Open the HTML directly, choose an instruction and goal, and scrub the native control tick.

From the repository, `run_closed_reach.sh` registers and executes the physical cohort on the authorized work pod. `finish_closed_reach.sh` replays the cameras and packages the complete reader from the HDD evidence. For an existing release, run `python encoder/dec28_straight/verify_closed_reach.py /media/raghav/HardDrive1/ActionTokenisation/dec28_straight/closed_reach` to check the matched physics, visual actions, numeric outcome and interactive controls.

### Independent LIBERO-90 confirmation

The source bank and online action readout used above were frozen again for all 78 LIBERO-90 tasks outside the earlier 12-task subset. See `confirm_reach_protocol.py` for the complete roster and `confirm_reach_report.py` for paired estimates over task IDs, normalized instructions and numbered scene families. The native catalog originates from `sim/dec28_servo/task_metadata.py`. The BDDL normalization, including separate hashes of setup and goal predicates, is implemented by `confirm_reach_bddl.py`.

The HDD folder `dec28_straight/confirm_reach` contains the prospective protocol, every native trajectory, native initialization and camera checks, task-definition archive, interactive reader and independent verification receipt. `run_confirm_reach.sh` executes the frozen study on the existing authorized work pod. `finish_confirm_reach.sh` packages the results. Use `python encoder/dec28_straight/verify_confirm_reach.py /media/raghav/HardDrive1/ActionTokenisation/dec28_straight` to recheck the released result on the HDD.
