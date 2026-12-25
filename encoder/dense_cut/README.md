# Exhaustive causal action-token stopping

Each complete twenty-tick block starts one destination at tick zero. Its second destination starts at exactly one of ticks 5 through 15. The learned router observes the current instruction-conditioned camera embedding, measured arm/finger state, and the preceding applied command. It can decide to launch immediately or observe an additional tick. The second destination is regenerated with the new starting observation and the token history already committed by the planner.

## What is trained

`cost_curve.py` evaluates all eleven interior splits using the same twenty expert observations and motor targets. The first plan is causal and identical across candidates. Each candidate has a genuinely different start state and enriched context for its second plan. The base autoregressive planner conditions on the actually completed first token. The low-level feedback decoder reads the observations available at each motor tick. The exhaustive label is the mean absolute error of all seven normalized commands across all twenty ticks.

`dense_model.py` represents the distribution over legal stopping times as sequential hazards. At each feasible tick it compares the exact motor cost of stopping now with the conditional future cost of delaying under the current policy. The geometric head reads full-dimensional turns in the enriched state at lags two and four. The capacity-matched direct head reads a learned coordinate of that state. The hard deployment threshold is calibrated on source validation. The independent fixed clock always selects tick ten.

- **Timing isolation.** All three geometry seeds, three direct seeds and the fixed clock share the same immutable trained destination producer and feedback decoder. Each causal router sees the same observations. The action model receives no update.
- **Joint training.** Independent geometry, direct and fixed policies begin from the same trained motor initialization. Their contextual destination residuals receive gradients through the feedback actions. Each condition uses the same demonstrations, windows, update count and seed schedule. All three schedules are also evaluated with the same trained weights.
- **Two evaluations.** The exhaustive menu measures each block conditional on the common fixed-clock canonical prefix. It gives an exact hindsight minimum over these eleven choices for the observed trajectory. Sustained evaluation reruns each policy from the start of each demonstration with its own complete token memory and includes incomplete final blocks. All test observations come from demonstrations. The prospective follow-up runs real closed-loop LIBERO with the same 16 starts per pure-timing policy.

## Held-out results

The ten held-out instructions supplied 379 demonstrations, 4,896 complete twenty-step windows and 101,469 total frames. The single-checkpoint hindsight menu reduced normalized action MAE from .80308 to .78814. Its ten-task paired improvement was .01490 [.01356,.01630]. Geometric timing obtained .80461 and direct timing .80328 on the same windows.

| Timing and motor training | Sustained normalized action MAE |
|---|---:|
| Shared motor, fixed ten ticks | .79859 |
| Shared motor, geometric stopping | .79996 |
| Shared motor, direct stopping | .79855 |
| Joint fixed-clock training | .75580 |
| Joint geometric training | .78688 |
| Joint direct training | .77459 |

Forcing jointly trained geometric weights onto the ten-tick clock gave .78715. The change from that same-weight clock to their learned timing had a paired task-macro interval of [−.00177,+.00193]. The oracle demonstrates that better cuts exist within this controlled menu. The causal heads recovered little of the improvement. Native task success is scored separately.

## Verification and visualization

`parity.py` compares 44 actual validation candidate losses with tickwise execution from four independent prefixes. Maximum absolute discrepancy was 0.000006. Altering every observation and previous command after a chosen tick had zero effect on earlier gate scores. `dense_runtime.py` enforces two launches per complete block, preserves independent episode state in `fork()`, and returns the actual 48-dimensional enriched router state for native traces.

`explorer.py` builds the portable `dense_cut/index.html` companion. The viewer shows every feasible split, three actual camera frames, and the exact motor errors for the first two held-out demonstrations. Select a block or a candidate launch to inspect both the clock and the trained routers. The HDD archive includes all sixteen trained weights, validation thresholds, restricted oracle tables, sustained launch indices, and both freeze receipts.
