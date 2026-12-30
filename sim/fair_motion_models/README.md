# Learned visual geometry for robot action timing

The local evidence reader is at `/media/raghav/HardDrive1/ActionTokenisation/fair_motion/reader/index.html`. It opens directly in a browser. Its interactive camera frames, feature overlays and three-dimensional trajectories are recorded examples. `architecture.pdf` and `dino_trajectory.pdf` are standalone figures in the same directory.

## What learns

1. An exterior and a wrist camera supply synchronized RGB at every observed control. A shared trainable spatial encoder keeps one global and sixteen local tokens per view. The compact experiment initializes a 64-wide network from selected channels in original INERTIA blocks 0 and 11. The intact experiment keeps all 12 original 768-wide blocks. The 112-pixel bridge uses the compact backbone, intact output-head widths, identical nonvisual initialization, and the same windows and update count as the intact model.
2. The mixer attends independently to each view using instruction, measured pose/fingers and previous applied command. It then mixes the observed temporal sequence into 96-dimensional states. Every boundary readout gets the current age and remaining ordered commands in the active plan.
3. The shared motor predicts twenty native seven-dimensional commands. A fixed policy pays for a new plan every ten controls. Adaptive policies may request at ages 3 through 19 and renew at age 20. A signed clock reads a full-dimensional oriented tangent change. A direct control reads a learned scalar. The separate ordinary-angle study fixes the mathematical cutter and trains the upstream path.
4. During demonstration learning, a probability of cutting makes the exact expected expert action cost and query cost differentiable across all feasible segmentations of a 40-control window. The real execution threshold is frozen on familiar calibration observations. The action traces use recorded expert feedback. Official closed-loop simulator trials provide a separate task-success endpoint.

`model.py` contains the compact sensor, policy and streaming interface. `objective.py` computes exact expected cost by triangular recurrence. `curvature.py` defines the immutable magnitude and cut-gradient suppression. `intact.py` and `bridge.py` implement the capacity comparison. `calibration.py` measures the actual induced schedule on complete held source recordings. `verify.py` checks exhaustive path probabilities, gradients, future-input intervention and streaming parity.

## The physical return supervision

`angle_return.py` uses paired full-task outcomes from a common frozen motor. At the same causal prefix, the robot either requests new commands earlier or waits. The complete task difference gives the cut’s expected-terminal-return gradient. This experiment adapts the observer while every native candidate action still comes from the same actor. Its registration, development-only selection, held-out choices and realized native score have separate receipts. A supplementary diagnostic freezes the full 240 updates alongside the original source-selected model.

## Data and evaluation

The source fits use 1,183 demonstrations from 30 familiar instructions. The 131 familiar calibration episodes cover 28 instructions. All ten LIBERO-10 instructions are excluded from the present action-policy gradients. The historical v1c encoder had already seen all 1,314 familiar demonstrations. Source physical intervention layouts are 17 and 36, calibration layout 7, and main native test layouts 18 and 34. The literal-angle native comparison is a registered secondary cohort. Separate recovery, public-policy and historical evidence retain their own test rosters.

The evidence root preserves per-model optimizer draws, source receipts and checkpoint digests. `demonstrations/` measures placement using identical gap counts and durations, including eight deterministic within-episode permutations with the same final partial chunk. `contact/` probes full regional camera features on an earlier, independently collected set of command-matched physical trials. `reader/examples.json` and `reader/example_lock.json` bind the visualizations to the observed episodes and source PCA samples. `compute/` reports active parameters, measured profiler operators and forward latency. Each study writes a completion receipt after independent output verification.
