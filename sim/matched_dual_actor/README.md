# Matched two-camera action timing

Open [the standalone replay](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/replay.html) for synchronized exterior and wrist images, the issued action and the learned state trajectory. The [companion native viewer](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_native/viewer/index.html) plays actual closed-loop robot trials.

## What the comparison isolates

A frozen, shared ordered-INERTIA encoder produces seventeen camera-specific, 32-dimensional projected tokens per view. The policy learns separate exterior and wrist projections, instruction- and proprioception-conditioned spatial attention, eight-frame causal temporal attention, and an ordered 20-command decoder. Every motor parameter starts from scratch. Measured finger position enters with the current robot state. The previously applied gripper command enters with the seven-dimensional previous action.

All arms issue a plan at the beginning of a 20-tick block. Fixed queries again at tick 10. The adaptive arms make this second query at a single observed tick from 5 through 15. The direct gate and geometric gate receive the actual held first plan and current and previous mixed states. The geometric gate subtracts the normalized incoming tangent from the normalized outgoing tangent in all 96 coordinates. It scores the resulting vector against a learned direction conditioned on the plan and preceding states. Training integrates the ordered demonstration action loss over all possible query times and their stop probabilities. The two adaptive policies also learn the cost contrast between querying now and following their future policy on the same demonstrations. Deployment reads only observations and commands available at the current tick.

Three seeds use the same source windows, initialization and gradient-update budget within each comparison. Both the 1,800-update and 18,000-update comparisons start from the same per-seed parameters. All models share 1,183 source training episodes and 131 held-out demonstration episodes. The exact observation fields are described in [the implementation](model.py); the exact field dimensions are in [the registration](protocol.json).

## Evidence and interpretation

- [Training receipts and source checksums](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/training_verified.json) cover all 18 trained checkpoints and both 810-block held-out evaluations.
- [Native learning-curve results](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/native_training_gain.json) cover 240 actual simulator executions. Within the same 30 familiar instructions at one initial-state index, fixed/direct/signed turn solved 11/10/13 at 1,800 updates and 30/30/30 at 18,000 updates. All six solved 0/10 excluded long instructions. These results estimate the effect of motor training at one fit seed and one reset per instruction.
- [Miniature model timing controls](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/findings.json) and [mature timing controls](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/mature/findings.json) include the cost of transplanting another demonstration’s clock at the same task and block position, gradient checks and alignment with gripper command switches. These costs use expert trajectories. Demonstration timestamps are 10 Hz and native simulation runs at 20 Hz.
- [The terminal credit experiment](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/terminal/native_results.json) uses measured full-task goals from two simulator futures of one frozen ACT motor. Its source-trained clock copies either update the final clock readout or update the complete clock-only visual/temporal observer. The action-generating motor remains byte-identical. Source validation selected zero updates for both complete observers. The separate eight-case physical test had zero outcome-changing pairs.
- [The physical fork follow-up](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/terminal_extension/native_results.json) applies the same eight frozen rules and original thresholds to additional predeclared instructions. The original eight cases retain their own report.

A [secondary efficiency check](/media/raghav/HardDrive1/ActionTokenisation/matched_dual_actor/native_efficiency.json) on all 30 shared successful mature tasks measured mean native completion times of 5.795 seconds fixed, 5.703 direct and 5.825 signed turn.

The native model loader is `ActorPolicy.load()` in [model.py](model.py). [terminal_runtime.py](terminal_runtime.py) keeps an outcome-trained clock and the original action motor separate. [archive.py](archive.py) rereads every source representation and compares all model and result hashes.

