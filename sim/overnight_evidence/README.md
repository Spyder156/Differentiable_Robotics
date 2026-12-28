# Evidence for object acquisition

This study asks whether observing a grasp lets a robot distinguish successful acquisition from an empty closure when both executions receive the same arm and gripper commands. It separates recognition from the value of retrying, and tests whether signed turns in an independently supervised observer recur across object families.

The complete result package opens locally at `/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/evidence/index.html`. The matched camera reader at `reader/index.html`, turn atlas, native recovery reader, machine-readable tables and paper figures live beside it. The browser uses ordinary local files.

## Populations

| Population | Units | Role |
|---|---:|---|
| Recorded reference motions | 28 distinct successful native demonstration starts, 39 acquisition phases, 15 instructions | Source commands and time alignment |
| Acquisition training | 1,740 executions | Observer optimization |
| Source validation | 580 executions | Checkpoint selection and thresholds |
| Familiar instruction, new initialization | 870 executions | Held-out recognition |
| New instruction and initialization | 400 executions, four instructions | Held-out recognition |
| Retry calibration | 60 states, four native paths per state | Source-only policy calibration |
| Retry evaluation | 180 states, four native paths per state, 27 separate live replications | Learned failure signal versus native task return |
| Reference-memory localization | 360 source-training and 120 source-validation observations | Learn to combine three causal RGB target estimates |
| Independent actuator test | 90 new states, five native paths per state, 27 separate live replications | Compare correction actions under the same gate |

Native LIBERO here runs with a 20 Hz control step. A matched acquisition group contains nominal replay, 12–23 mm and 36–60 mm requested target translations, a source-timed contact-friction change, and a temporary force/friction change after expected grasp. Each group shares instruction, reference action tape, source target phase and native initialization. The two non-positional perturbations begin after reset. `physics_inventory.json` describes what happened in actual physics, including discordance, unchanged comparisons and visualization parity.

The physical condition has a strong prior effect on acquisition frequency. `stratified/results.json` grants the disturbance ID to a source-fitted prior, separates beneficial and harmful offsets, and measures discrimination while fixing instruction, target, reference tape and disturbance. `binding/` asks whether changing the requested object changes the prediction in a scene-dependent way. Named queries come from the registered object vocabulary.

## Data contract

Each `data/<split>/<id>.npz` is one physical episode window. `manifest.jsonl` maps its case, source motion, target index, initialization, perturbation and split.

| Field | Meaning |
|---|---|
| `ticks[T]` | Integer native controls from episode reset |
| `rgb[T,128,128,3]`, `wrist[T,128,128,3]` | Synchronized exterior and wrist RGB, orientation normalized |
| `q[T,8]` | Measured end-effector xyz, axis angle and two finger joint positions |
| `actions[T-1,7]` | Applied control from each frame to the following frame |
| `previous[7]` | Applied control immediately preceding the recorded window |
| `language`, `ref_close`, `ref_grasp`, `ref_lift`, `decision` | Natural task instruction and fixed source-tape landmarks |
| `truth_objects[O]`, `truth_target` | Native object names and target index |
| `truth_positions[T,O,3]`, `truth_z0[O]` | Native free-object positions and settled baseline heights |
| `truth_touch[T,O,2]`, `truth_grasp[T,O]` | Left/right tactile collision and named bilateral fingerpad contact |
| `truth_clauses[T,C]`, `truth_clause_names`, `truth_terminal` | Native goal predicates and terminal success reached in this captured window |

The primary label requires three consecutive native ticks with a genuine named bilateral grasp and at least 25 mm of held rise by the registered decision. Source phase selection supplies a common opportunity, so these data do not test autonomous grasp-phase discovery. The perturbation and private `truth_` fields never enter an observation reader or deployed correction.

`features/<split>/<id>.npz` contains every second native observation. Per camera, the fixed DINOv2-base encoder returns one CLS vector plus a 4×4 grid of patch averages. Each of the 17 groups has 768 coordinates. Observers train on a frozen 96-dimensional orthogonal storage projection per group, with task text, goal-object question, applied command and robot measurements according to the registered model. Full DINO distances and turns are measured before projection. `outcome[target]` gives the stable-acquisition label. `turns/raw/` contains complete signed 26,112-coordinate two-view turn and chord descriptors. The overnight camera preprocessing uses bicubic tensor resizing for both training and deployment.

## Comparisons

- Causal and observed-prefix bidirectional attention operate only on frames that have already arrived. The second can revise the original closure token after observing the lift. Single-frame, visual, proprioceptive, arm, finger, command, single-camera and no-goal controls share the registered backbone and checkpoint rule. Each family uses fit seeds 11, 22 and 33.
- `sensory_split/` replaces the entire robot or camera histories with their nominal counterpart at a common observed time. `latency/` aligns to the hidden force/friction onset; `visible_changes.json` reports the time to a full-space DINO difference relative to source motion.
- `turn_retrieval/` uses an independently fitted observer trained with individual examples and physical labels. The gallery excludes the query object family, instruction and source tape. Baselines include raw camera, robot state, commands, initialized weights, shuffled physical training labels, whole-episode within-group evaluation-label permutations, unsigned directions, net chord and removal of the fitted readout subspace. The stored direction is the outgoing unit tangent minus the incoming unit tangent. A centered descriptor becomes observable only at its right edge.
- `recovery/decision_lock.json` freezes all choices before native test branches. `recovery/outcomes.json` includes matched actions, reset/prefix verification, every terminal result, successes gained and lost, exact timing and call controls, and live deployment parity. The retry uses one successful, annotated same-instruction visual reference. A demonstrated visual reference is part of the test input.
- `tracking/` is a separate follow-up prompted by a source-calibration failure after occlusion. It learns which of three visual matches to trust. Source native target displacements train the shared localizer. Every prospective path receives only reference imagery/mask and camera calibration, actual images, measured wrist/fingers and previous commands. New held-out instructions provide zero target-coordinate supervision.

## Reproduction

The archive includes source command tapes, frozen recipes, training/test manifests, source-only inputs, all native measurements, weight files and SHA-256 receipts. `register.py`, `register_recovery.py` and `register_tracking.py` build the rosters from the original local demonstration library. `stage.sh` and `stage_vision.sh` use the project's prepared LIBERO runtime and cached public DINO snapshot. The native process uses the prepared Python 3.8 interpreter. Learned observers and offline analyses use the CUDA environment.

Use `run_study.sh` inside the prepared dedicated worker's `/workspace/evidence` workspace after staging the registered inputs, source code and runtime. It orders collection, feature extraction, training, prospective decision sealing, branch execution, analysis and publication. Resume that script only after confirming prior supervisors have stopped. The paper page can also be rebuilt from the sealed result package with `report.py`, `reader.py`, `control_reader.py` and `publish.py`. `archive.py verify <archive-root>` verifies every scientific payload against the remote manifest.

The bounded contact replication registers its own 640 source calibrations and 588 prospective native episodes with `register_gentle.py`. `gentle_source.sh` and `gentle_queue.sh` run the source-only selection before test episodes and reserve the trained observers unchanged. Its two eight-tick transfer archives retain every full prefix at their separate acquisition and retention landmarks. `gentle/index.html` displays actual matched camera pairs and all physical denominators.
