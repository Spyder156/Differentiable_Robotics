# Can a fresh ACT proposal recover a disrupted grasp?

The frozen actor proposes 20 ordered commands for a robot that normally executes ten. Halfway through the committed ten, the robot can already see its hand closing. One branch executes the remaining five commands. A second reads the robot's current observation history, calls the **same actor**, executes five commands from this fresh proposal, then returns to the common ten-step cadence. Two such opportunities are tested. A separate pair of branches invokes a supplied task-specific recovery controller at either opportunity. Each rollout ends at the native LIBERO success predicate or its suite horizon.

| Intervention | Information and support | Additional ACT calls |
|---|---|---|
| Carry | Exterior image, hand pose, measured fingers, previous applied action, instruction | None |
| Fresh at either opportunity | Same ACT, with all measurements up to the actual decision | One if eligible |
| Supplied recovery | Stored task-specific source image and target mask, camera calibration, demonstrated hand poses, reference commands and annotated source phases. Online reference registration uses the current image and measured hand pose. | No further ACT proposals after diversion |

The simulator introduces a nominal condition, two physical position offsets, reduced friction and a slip impulse. Position/force changes affect the named object. These hidden variables never enter the ACT. The source fallback opportunities and reference assistance grant access to one demonstration of each registered instruction, including instructions held out from the recovery readout. The old ACT was trained on the short suites. Its original training excluded the long benchmark.

Each branch starts from an independently reconstructed state and replays the *actual* reference motor actions until the fork. We store simulation-state, measured robot-state and both image hashes at each tick. Each source file contains dense pre-action camera features, pose, preceding applied control and the command actually executed. The held-out data publishes only causal observed histories for gate fitting and keeps terminal branch outcomes separate. The native camera renders 256×256. Recovery uses the historical 128px observation scale before source registration.

## Reproduction

1. Run `design.py REFERENCE_INPUTS BIDI_CHECKPOINT HDD_STUDY_ROOT` to register the full split.
2. Stage the original reference package under `reference/`, ACT source under `actor/`, camera/CLIP inputs under `inputs/`, the checkpoint as `bidi_11.pt`, and this directory under `study/`. Set `RECOVERY_INTEGRATION` and `INERTIA_V1C` on the worker.
3. The local `relay.py HDD_STUDY_ROOT ssh ... 'python -u study/driver.py --width 7 --parity'` runs native physics and the GPU policy on the worker and validates each byte stream before writing to the HDD. The worker retains only the small static inputs and its own native sockets.
4. Run `verify.py HDD_STUDY_ROOT source` and `verify.py HDD_STUDY_ROOT test` for command/prefix and artifact integrity checks. Neither verifier reads terminal rewards.

The registry and data distinguish the short motor's physical execution from supplied reference assistance. A useful recovery button does not by itself establish that a new proposal from the original ACT can recover.

## A learned action intention in the same motor

`Intention` conditions the original ACT action queries and latent token on the observed onset memory, current memory, measured hand states, preceding applied command and time since the policy invoked the option. The four original decoder blocks remain shared. A learned residual adjusts their action readout. The neutral token returns the original ACT plan exactly. The active token persists through the native terminal goal or horizon, refreshing from the actual camera every ten controls. At invocation it emits a new proposal for the five remaining controls in the current chunk.

The actor and clock learn at separate stages. The decoder adapter learns ordered commands from successful source recovery suffixes, with auxiliary measured hand displacement and gripper supervision. The timing mixer learns from the *learned actuator's own physical terminal outcomes* on two independent layouts. It reads the actual goal, current observation history and previously committed plan before deciding whether to switch. Geometry and direct readouts have the same action option. The pre-scheduled opportunities and the clock's action choice are distinct.

| Component | Source exposure | Frozen physical test |
|---|---|---|
| Correction action content | Successful replayed recovery prefixes from layouts 31 and 28. Four enrolled tasks produced positive commands, two produced none. | Same 90 held-out native starts at 30 and 16 |
| When to invoke the learned action | 60 independently generated action-value triplets at new layouts 22 and 46, across the six enrolled tasks | Same high-dimensional token trajectory and head submitted to a live native robot |
| Same-budget controls | Source-selected fixed schedule, source-rate random timing, task-matched timing permutations, forced early/late and frozen neutral token | Each learned native choice has physically executed alternatives |
| Generic reset motion | Eight fixed open/lift commands shared by every source recovery | One balanced 45-start late-opportunity panel with the same ACT calls |

`intent_protocol.py`, `controls.py` and `option_chance.py register` create the prospective registries. `train_intention.py` consumes the compact source teaching archive through standard input. The `option_workflow.py` coordinator verifies weights, executes a separate calibration roster, fits the gates, and deploys the frozen clocks. `option_rollout.run_one` also accepts a task-independent `grid` and optional `forced_tick` for separate stopping studies. `supervise.py` deploys source-matched ordinary and corrected ACTs and a stale-plan phase restart.

`intent_report.py` produces an offline paper figure, camera filmstrips and all per-start outcomes. `geometry_view.py` produces an interactive view of the 192-dimensional ACT timing trajectories in one source-fitted PCA basis, synchronized to actual exterior and wrist frames. `contact_timing.py`, `reacquisition.py`, `motor_drift.py` and `teacher_forcing.py` distinguish target contact, actual reacquisition, closed-loop drift and teacher-forced action prediction.

## How the mixer gets credit

For one physical start, let $R_e$, $R_l$ and $R_c$ be the measured terminal successes from invoking early, invoking late or carrying on. The source training probability of invoking at stage $j$ is $p_j=\operatorname{sigmoid}(3s_j)$, where $s_j$ is the gate's bounded utility. Training maximizes

\[
p_e R_e + (1-p_e)\big[p_lR_l+(1-p_l)R_c\big].
\]

If an early switch succeeds and waiting usually fails, the gradient raises the early score. If all three real futures finish identically, that start gives no terminal-outcome preference. The signed model changes the observed embedding path that produces its score. The direct model changes a readout of the latest enriched vector. At native deployment each uses the same hard cutoff at zero and can switch at most once. This is differentiable credit for the learned temporal representation using measured counterfactual returns. The physical solver is sampled, and the visual encoder and the persistent motor are frozen during gate fitting.

## What can the recovery see?

The physical actor reads the latest exterior RGB features, measured hand pose and fingers, previous applied action, instruction, and time since invocation. The second camera and named-object contact flags are retained for audit and playback. The analysis distinguishes an object already held at the late opportunity from a new grasp and lift after both fingers were clear for at least two samples.

The frozen-camera probe replays both measured reference trajectories for each instruction, condition and opportunity at the two official test layouts. On each trajectory it holds the invocation image fixed or supplies the other layout's exterior features at the same elapsed control tick. Other measured inputs stay on the robot's original path. Every comparison stops at the common available duration or 128 controls. This probe measures action dependence on visual feedback along reference-actuated histories. The native policy rollouts separately measure task completion on the motor's own observations.

`motion_reader.py` preserves both native views at each archived eight-control sample and terminal frame. The standalone report synchronizes any two policies by native control tick and names the physical goal predicates using the same official BDDL parser as LIBERO. `audit_deployments.py` reconstructs each control from the action proposal and records any pre-invocation differences in physics, state, cameras or applied command.

For independent training-coverage comparisons, `train_intention.py --source-roster roster.json --output run_dir ROOT` consumes the same stdin teaching archive format. Each roster entry contains `id`, `arm` and the SHA-256 of the exact embedded NPZ bytes in `sha`. Training verifies every registered entry and writes the roster and draw-schedule digests alongside the weights. The original 55-suffix run used the default source layout filter and its original trainer is preserved in the scientific archive.
