# Native credit for choosing a new robot action plan

The experiment asks whether changing a single plan renewal can affect the whole LIBERO task, whether the difference can train a visual representation, and whether the resulting policy succeeds when it controls the timing repeatedly.

## What the robot sees and controls

Both clocks receive the same twelve observed exterior/wrist RGB frames, measured end-effector pose and finger positions, previously applied commands, instruction, and ordered twenty-command plan. A common seed-11 motor trained for 2,400 updates supplies all seven coordinates of each next action. The scheduler may request a new plan between three and twenty physical controls after its last request. The fixed baseline requests one every ten. The geometric observer uses the change of tangent of a 96-dimensional, plan-conditioned temporal path. The direct observer uses the current mixed state. Both include a learned direction, offset and the same elapsed-age term.

## Where the supervision comes from

For a particular real simulator state, two native executions choose to refresh earlier or continue the current plan for a few more controls. Each then completes the task independently. If one robot reaches the goal and the other fails, their binary return difference supplies a signed gradient to the refresh probability. Equal outcomes supply zero terminal gradient. During the original source collection both branches return to a common fixed-ten schedule. During the separately registered on-policy extension they return to the same initiating learned clock.

The action-producing weights stay frozen in the primary experiment. A second copy of the camera, temporal mixer, and timing pathway may learn from the actual goal difference. The readout-only control freezes the observer as well. The unified control shares the adapted observer with its action decoder and adds a measured-plan distillation loss.

## Cohorts and reports

All large inputs, receipts and native records live under `/media/raghav/HardDrive1/ActionTokenisation/fair_motion/credit`. All private image models and live physics run on the original prepared RunPod.

| Output | Interpretation |
|---|---|
| `source/release/verified.json` | Verified provenance of the 270 enrolled source pairs. Layouts 17/36 supply fitting and layout 7 supplies selection. The ten longer instructions are excluded. |
| `source/release/physical_support.json` | Counts of early-only and later-only successes, accessible opportunities, physical mismatches and instruction-resampled uncertainty. |
| `models/weights_lock.json` | All 24 fitted recipes, seeds, selected parameters, source receipts and calibration reports. The three fit seeds share one original action-producing motor. |
| `heldout/grade.json` | One-fork policy choices scored on prospective layouts 18/34 with actual measured future outcomes. This measures a single decision on the common parent’s history. |
| `native/summary.json` | Free-running task success, actual paid plans and terminal steps. Comparisons include only complete task-balanced waves. |
| `native/prefix.json` and `native/equivalent.json` | Independent pre-choice action and sensor checks, and identification of checkpoints with exactly identical executing parameter values. |
| `fullstep/summary.json` | Source-calibrated physical deployment of the genuine 240-update heads against the same starting and selected clocks. |
| `fullstep/duration/summary.json` | Full-step clocks versus source-native interval donors on the balanced sixteen starts. |
| `onpolicy/release/verified.json` and `onpolicy/models/weights_lock.json` | New source physical forks from both learned clock distributions and the matched treatment masking only the added advantages. |
| `onpolicy/confirmation/summary.json` | Separate, reserved prospective treatment test, permitted only after its final readiness digest is confirmed. |

The mature comparison has a separate enrollment, weight lock and deployment scope. Its common seed-11 action motor trained for 9,600 updates on the same demonstrations. The two timing observers start from the corresponding mature, independently imitation-trained direct and geometric policies. Each observer sees the same 180 registered pairs from the two warm clocks' own physical trajectories on layouts 17/36/7. Each fitted and masked policy receives 60 updates before deployment. All seven conditions run on one separate layout, 33, across all 40 instructions. The 240-update curves and source-selected steps are recorded independently of this prespecified test. The middle and mature source trajectories differ in both the motor and initializing clock.

| Mature output | Interpretation |
|---|---|
| `mature/registration.json` and `mature/layout_selection.json` | Fixed algorithm, parent checksums, 360 native source futures, 280 target episodes, source-only selection and fresh test layout. |
| `mature/source/release/verified.json` and `mature/source_comparison.json` | Strictly paired real native outcomes, including source coverage, donor history and before/after query accounting. |
| `mature/fits/weights_lock.json` | All measured and masked fits, same RNG row stream and full terminal derivatives. Pure warm counterparts retain their published points and thresholds. |
| `mature/native/deployment_lock.json` and `mature/summary.json` | Exact tested checkpoint/threshold provenance, prospective goal and named held-lift counts, paid calls, genuine predecision matches and instruction-paired intervals. |
| `native/independent_anchor.json` | Separate fixed-motor reproduction in both native implementations and exact lookups of the 2,400 and 9,600 update policies. |

A live source/target film reader is served on the workstation at `http://127.0.0.1:8854/`. The adjacent self-contained HTML and image folders also open directly from `reader/index.html`. The reserved gallery compares all seven original treatment arms on 16 new states. The mature gallery offers the seven mature conditions on the separately registered task roster when its endpoint is complete. The native viewer reconstructs each decision from the full path and fitted direction on the actual control tick. PCA uses only source-fit states for display.

## Reproduction stages

1. Freeze `protocol.py`, `fit_protocol.json`, the original supervised parent receipt and all study registries. Run `source.sh` to stream and verify the original source physics before fitting.
2. `fit_dispatch.py` sends the verified source observations, measured native rewards and goal-free validation tapes to the original GPU. All checkpoint and source hashes are returned to HDD.
3. Run the separately registered magnitude-clock and retained-step calibrations. The held-out fork collector opens after their locks. `blind.py` consumes only observed sensor histories, and `evidence.py --phase heldout --complete --release` checks both independent choice locks before scoring.
4. `whole_dispatch.py` and `whole_grade.py` perform and verify repeated native deployments. `fullstep.py` and `fullstep_native.py` use the same action interface and action-value verification.
5. `onpolicy_host.py` collects the new shared source stream and verifies both donor origins. `onpolicy_fit.py` compares the real added reward with the matched masked update. `confirm.py` requires the source-locked readiness digest before consuming any reserved layout.
6. `reader.py` regenerates the local interface from completed HDD evidence. Preserve raw records and all enrolled denominators when reporting.

The native-observation checker compares both camera streams, solver-state fingerprints, measured robot coordinates, applied command prefixes and the active ordered plan. A tiny wrist-render discrepancy can fail the strict criterion even if the controls match. Source-trained thresholds target fixed-ten call usage on recorded observations. Actual autonomous costs are counted again, and the separate equal-mean-cost analysis interpolates prechosen abort-at-query limits.

The original three physics slots are reused for the supplement. Run `mature_study.py --mode register` before any new reset and `mature_study.py --mode run --width 3` to collect, fit and deploy. That queue waits for the primary repeats, reserved comparison and source-duration controls, and carries an explicit 17:30 UTC cutoff on the dated study. Both standard and wrist camera features remain on the original prepared pod or the project HDD.
