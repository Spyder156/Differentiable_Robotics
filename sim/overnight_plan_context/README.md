# Plan-conditioned action timing

This experiment asks whether knowing the unexecuted commands of the active motor plan helps a robot make a better decision about replacing it. The main protocol was sealed after earlier LIBERO clock comparisons and before fitting these actors. It covers all forty tasks in the four standard LIBERO suites at new initialization IDs 19 and 44. The 30 familiar and ten demonstration-excluded tasks are reported separately. The fixed original INERTIA v1c had already fitted all 1,314 familiar demonstrations, including the 131 later motor-validation episodes. Its historical gradient fit excluded all 379 LIBERO-10 demonstrations; a subset was used in earlier visual diagnostic evaluation.

## Learned path and motor

Every seed starts from its previously fitted fixed-six ACT. At block onset the actor sees an exterior camera stream, robot state, actual previous commands and the instruction, and predicts ten ordered native commands. The same motor supplies the conditioning proposal during training and deployment. The training histories come from demonstrations, whose physical states still follow expert actions.

Each timing opportunity re-encodes eight observed frames. A goal-conditioned attention query reads the unexecuted command slots. Every model knows the exact plan age in issued-command slots and which slots remain. Source demonstration records are 10 Hz, while native simulation executes at 20 Hz. Slot alignment matches the number of commands; the wall-clock interval represented by a source sample is different, and historical demonstration actuation dwell is unverified. The blind models receive zero-valued command contents. The full 2,304-coordinate visual path feeds both the timing rule and the motor decoder. A separate seven-frame pass predicts the full signed turn using only the preceding observed prefix and the plan that was available then.

| Timing rule | Statistic |
|---|---|
| Direct | A learned scalar on current contextual motor memory and its change |
| Unsigned turn | Half the norm of the difference between outgoing and incoming unit tangents |
| Signed prediction error | Half the distance between the realized tangent difference and its preceding full-space prediction |
| Alignment removed | Same signed-model weights, with the inner product between predicted and actual turns set to zero in the squared distance |

All five training arms carry the same auxiliary full-space prediction task. The timing loss marginalizes the five admissible second-launch times and charges each candidate for the ordered twelve-command action sequence. The goal is an imitation target at training time. Native task predicates enter only independent evaluation. Every complete twelve-control native block has two plan calls. The planner always receives a new plan opportunity at the block boundary.

## Controls and artifacts

The same motor runs three ways, using learned timing, a duration sampled from source-validation frequencies, or a fixed six-control timing. The learned and random timing executions use exactly the same uniform draws indexed by task, initial state, block and candidate phase. These draws are also shared across training seeds. Native intervals therefore describe the enrolled instructions under this fixed common-noise realization. A common original fixed-six controller runs in all three seeds. The signed model has a fourth intervention that removes only realized-versus-predicted directional alignment. The validation-only plan-swap audit keeps actual motor proposals fixed while testing sensitivity of the timing distribution.

The owner of the existing policy worker archives the following directory under `/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/joint/plan_context`.

- `protocol.json` records cohort, controls, source dependencies and code hashes.
- `locks/` contains exact source minibatch receipts, checkpoint choices, gradient and sensor tests.
- `native/` contains executed actions, proposals, measured states, periodic RGB films, physical goal predicates and hashes of the suffix passed to the timing decision.
- `summary.json` reports native goals, realized planning rates, spans and paired instruction-level bootstrap intervals.
- `report/index.html` displays aligned films from two prespecified physical starts.
- `verified.json` seals all registered native trajectories, locked weights and protocol.

