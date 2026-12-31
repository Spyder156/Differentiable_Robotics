# Within-plan pacing on a frozen LIBERO motor

The unchanged dual-view ACT consumes two camera streams, measured robot and finger state, the previous applied command, and a language embedding. Every paid query returns twenty ordered seven-component commands. A separate learned head controls how much of the current plan is executed during four real control ticks. It learns from the differences in official task completion between matched native normal, half-speed and hold branches.

At normal speed the actuator copies the original command exactly. Half-speed integrates its fractional Cartesian displacement and incremental rotation, and holds the discrete jaw command over its original interval. A hold applies zero incremental translation and rotation and retains the previous applied jaw setting. The controller's physical tick advances under all three settings. A fresh paid plan resets the phase. Foundation-model training, static object coordinates and contact supervision are absent from these heads.

## Comparisons

The primary study evaluates all forty LIBERO instructions on initializations 38 and 46. The four treatments cross fixed or geometric launch timing with ordinary or learned phase advance. Both launch policies pay for exactly two proposals per completed twenty-control block. The geometry policy uses the arrived full 96-dimensional turn score to place the second query between ticks five and fifteen. The constrained timing comparison, the source of both clocks, and the actual per-trial costs are recorded in the protocol. Early success can shorten a rollout and reduce its total cost.

The two samplers train the identical rate head from the same three realized terminal returns at every strictly matched reached source fork. One samples uniformly. The other increases the probability of a source fork when its achieved goals differ. Three paired seeds share initialization, update count, uniform quantiles and validation rules. An independent single-pulse study seals predictions before its held-out outcomes on layouts 21 and 43 are available.

The donor control replays one task's actual care choices on the other registered layout, preserving the fixed plan-query cadence and opportunity order. The independent improvement study adds counterfactual experience after the first frozen pacing policy has visited off-demonstration states. Its two matched continuations are evaluated alongside the prior learned policy on new layouts 11 and 41. Each recurrence, opportunity and selection rule is defined in the frozen protocol.

## Entry points

| File | Purpose |
|---|---|
| `register.py`, `extensions.py` | Seal cohorts, information access, launch schedules and estimands |
| `phase.py`, `test_phase.py` | Physical actuator and tests of Cartesian increments, rotational order and the discrete jaw |
| `native.py`, `run.py` | Execute real simulator trials and stream commands, proposals, physical contacts, camera hashes and footage |
| `fit.py`, `policy.py` | Fit and deploy the return-trained rate head |
| `blind.py`, `heldout.py` | Seal and grade independent single-event choices |
| `extra_native.py`, `iteration.py` | Execute donor and policy-iteration interventions and fit their matched continuations |
| `audit.py`, `first_pulse.py`, `extra_report.py` | Reconstruct applied commands, verify calls, measure first-pulse physical movement and estimate paired effects |
| `report.py` | Generate the offline reader and synchronized exterior/wrist recordings |

Run `python sim/care_pacing/test_phase.py` to check the actuator independently of the simulator. The native jobs require the project's prepared simulator, authorized camera and motor assets. Trial archives are streamed to the study drive. The code retains the originally issued plans, actual commands, phase increments, measured state, RGB hashes, contact receipts and complete official outcomes. The training and viewer code operate on those archived records.

## Rate learning and action semantics

The 342 inputs are the frozen mixed state (96), normalized tangent difference (96), learned direction (96), current measured robot and finger state (8), previous applied command (7), the next five previously proposed commands (35), and four scalars for age, bend, signed turn and threshold margin. A 16,562-parameter MLP with a 48-unit SiLU hidden layer estimates two advantages: terminal success under half or hold minus terminal success under normal. All three outcomes came from independently executed physical branches with matching arrival histories. The normal action has zero reference advantage. The validation-calibrated price is subtracted from both non-normal predictions before taking the highest utility.

For an original plan command interval, fractional translation scales the Cartesian increment. Fractional rotation scales the axis-angle increment at the native 0.5-radian command scale, and successive rotations compose in the original world-frame order. An exact unit advance from an integer index copies the complete original command byte for byte. The jaw sign is sampled at the start of the consumed interval. Zero advance uses the previous applied jaw sign; the simulator and the physical fingers continue moving under the command.

The two training samplers share all source cases. Consequence weighting gives five times the sampling mass to a source history if normal, half or hold lead to different terminal success. The original grid trains to 480 updates. A pre-fit amendment selects one common checkpoint depth per sampler pair using only source validation, ensuring exact equality of the deployed gradient counts. Individually selected snapshots and final-480 snapshots are archived as diagnostics. Three fit seeds vary only the rate head; every whole-policy trial uses the same frozen motion generator.

## What the turn sees after the actuator slows

The original clock indexes the remaining proposal by physical ticks elapsed. A slowdown or hold leaves the motor at an earlier command in that proposal. The independently registered queue comparison reconstructs the executable tail for each of the three observed frames used to compute the turn. It uses the attained phase, previously applied jaw and any remaining controls in the already committed pulse. Its separate elapsed-time renewal prior still uses physical ticks. Both implementations issue exactly two proposals per complete block of twenty controls.

`queue_parity.py` checks the score equations on complete source images. `queue_run.py shadow` repeats eight primary starts under the original clock and records both candidate decisions without changing what is applied. `queue_run.py train` and `validation` collect observed returns from the altered controller's own states. `queue_fit.py` compares exposure to those returns with exposure to fixed-calendar returns at the same source initializations, fitting on the intersection of eligible source scenes. On all eighty independent starts at layouts 11 and 41, `queue_run.py test` deploys the original wall-clock rule and four actual-queue variants. `queue_report.py` records decision reversals, queue lag, all official endpoints, actual costs and paired task-cluster intervals.
