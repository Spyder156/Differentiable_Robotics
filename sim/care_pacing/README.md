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
