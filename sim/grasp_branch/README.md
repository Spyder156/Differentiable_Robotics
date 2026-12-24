# Exact-state branches for mug placement

This experiment uses the native LIBERO-90 task `LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate`. A Panda approaches the white mug, closes its fingers, and begins lifting. The experimental decision is whether to transport the current grasp to the plate or put it down, reopen, and reacquire it. The outcome is LIBERO’s own mug-on-plate predicate after release and retreat.

## Physical intervention

Each trial starts from an official LIBERO initial state. Before the approach, the mug is translated horizontally in simulation. The nominal reaching plan remains tied to the initial pose, so the robot attempts the same closure under different grasp alignments. Within each group of eight perturbations, two horizontal radii are sampled from 0–8 mm, four from 9–53 mm and two from 53–85 mm, with independently sampled azimuths. Both branches include the same physical interactions up to the decision.

The scripted lower-level executor has privileged nominal scene calibration and a known plate destination. Its expert retry uses the rotated mug-handle position at the decision as a world-coordinate grasp target. A learned visual target can replace those coordinates. The fresh-view callback accepts the last eight real camera frames after release and retraction to update the target immediately before reacquisition. Those alternatives retain the same OSC position servo and commanded grasp height. They test the placement of a high-level decision and the source of retry localization; the entire low-level policy is not learned.

## Split and measurements

- **Train:** initial states 0–29, 240 physical trials.
- **Validation:** initial states 30–37, 64 trials.
- **Prospective:** initial states 38–49, 96 trials. The single-opportunity and free-timing suites use independent perturbation draws on these same 12 initial states.
- Each observation package contains the last 32 consecutive frames, 128×128 agent-view RGB, eight proprioceptive channels (EEF position, EEF axis-angle, finger qpos), the seven commands that led to those frames, and the index of the final observation.
- Integer split labels and diagnostic scene state are outside the model inputs. Test collection exports a blind manifest; the private directory is for simulator replay verification.
- Diagnostic contact uses the native bilateral-contact predicate. Physical lift is change in mug-body height from the initial state. Neither substitutes for the final native task outcome.

## Decision protocols

The one-shot experiment schedules a single candidate after 1–8 lift steps. A fresh simulator process replays the exact pre-intervention prefix to execute the chosen continuation. The hash includes flattened MuJoCo state, solver warmstart, actuator controls, gripper internal target, Cartesian controller goals, and the complete observation and command sequence. Divergence aborts the run.

The free-timing experiment samples fresh perturbations and issues four successive candidate observation histories at post-closure steps 1, 3, 5, and 8. A causal policy can refresh at its first threshold crossing or continue the nominal plan. After prospective policy choices are sealed, five physical paths per trial measure the complete outcome matrix: continue through the lift, or reacquire after each of the four eligible steps. The frozen policy chooses a specific entry; the remaining entries support paired timing-only interventions and an oracle ceiling. The simulator saves 12 actual branch frames per path.

## Entry points

Run the native scripts with the prepared LIBERO simulator interpreter, `/workspace/sim/venv/bin/python`. Place sources under `/workspace/aktok/grasp_branch/code`.

1. `bash code/launch.sh` builds the one-shot data and split manifests under `dataset/`.
2. `generate.py --choices choices.jsonl --out outcomes --shard 0 --shards 1` executes deduplicated one-shot native branches. Choice rows specify `id`, `replan` and optionally `retry_xy`. This command is run only after evaluation choices are frozen.
3. `timing.py --split validation` and `timing.py --split test` produce the four causal candidate prefixes per trial. The native test code generates no outcome at this stage. `timing_features.py timing` uses the project's DINO and INERTIA extractors under the main GPU Python runtime.
4. `bash code/run_timing_outcomes.sh 4` executes the frozen 480-path temporal protocol, verifies every requested result key and frame artifact, and writes `timing/native_outcomes.jsonl`.

## Learning the value of waiting

A secondary study collects the complete five-way payoff matrix on 240 additional training perturbations. Each training trial contributes the native success of continuing and of reacquiring at each eligible step. Initial-state IDs stay disjoint across train, validation, and test.

At step 8 the model regresses the observed utility difference between reacquiring and continuing. At earlier steps its target compares reacquiring now with the realized success of running a trained policy from the next opportunity onward. A refresh incurs a single price in success-probability units. The policy that supplies a waiting target excludes the entire initial-state fold of that target, recursively throughout induction. On deployment the gate sees the current causal INERTIA embedding history, finger positions, end-effector motion and issued commands.

The model uses three radial basis kernels (weights 0.5 for the fingers, 0.2 for end-effector and command history, 0.3 for INERTIA). The model fits its bandwidth and scaling from training data. A 41-point price grid spanning zero to one is calibrated against a half-call budget on the 64 label-free validation trials. Each of four separately trained fixed-time gates is calibrated to the resulting validation call count. A second comparison uses its frozen scores and the exact realized test call budget; that comparison requires knowledge of the cohort size and call count.

Run four shards of `timing_train.py stopping SHARD 4`, followed by `timing_train_features.py stopping` and `bash code/run_stopping_fit.sh`. The runner seals the trained model, every candidate advantage and each policy choice in `stopping/lock/` before joining previous native timing outcomes. This is a secondary experiment on the same test perturbations as the first-crossing study. The committed model can score one causal prefix using `score_current` in `stopping.py`.
