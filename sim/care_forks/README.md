# Single-event motion interventions in LIBERO

All policies share the frozen dual-camera ACT checkpoint `fixed_11_9600.pt` (seed 11, SHA-256 begins `cf561dd7`). Each query produces 20 ordered seven-coordinate controls. Every native step is 0.05 seconds. The robot's measured state and the commands actually applied are fed back to the actor.

## Read the released dataset

The HDD root is `/media/raghav/HardDrive1/ActionTokenisation/care_study/forks`. Each of `fit`, `validation`, and `test` contains the following files.

| File | Contents |
|---|---|
| `release/cases.json` | Every registered case, including unreached and nonidentical prefixes. Includes six terminal goals, duration, paid queries, trigger reason and the exact fields that differed. |
| `release/compact.npz` | One strict reached case per row, all measured before the branch. Includes the seven previous command coordinates, eight measured robot-state coordinates, the active 20×7 queue, the 12-token window metadata, last mixed state, three path vectors, 96D turn and its reference axis. |
| `release/sensor.npz` | The same rows and fields, plus both RGB camera histories, each shaped [N, 12, 56, 56, 3]. |
| `release/rewards.npz` | Aligned identifiers, ordered condition names, success flags [N, 6], elapsed native controls [N, 6] and paid planner queries [N, 6]. |
| `branches/<id>_<arm>.npz` | Per-control measured robot state, applied 7D action, previous applied action, launch times, native 20×7 plans, within-plan phase, fractional advance, final predicates, target grasp/rise and original downsampled exterior/wrist frames with native ticks. |
| `transport.jsonl` | Each native file's size and original emitter SHA-256. The integrity audit reads every file, verifies the trajectory's control schedule, and reconstructs the commands on every nonordinary phase. |

```python
from pathlib import Path
import numpy as np

release = Path("/media/raghav/HardDrive1/ActionTokenisation/care_study/forks/fit/release")
with np.load(release / "compact.npz") as inputs, np.load(release / "rewards.npz") as outcomes:
    assert np.array_equal(inputs["id"], outcomes["ids"])
    arms = outcomes["arms"].tolist()
    goals = outcomes["goals"].astype(int)
    slow_advantage = goals[:, arms.index("slow")] - goals[:, arms.index("normal")]
    turn = inputs["delta"]  # 96 coordinates at the single observed fork
```

`front` and `wrist` are the native camera images after the exact motor resize. `sensor_q` contains end-effector XYZ, axis-angle orientation and bilateral finger positions; `sensor_prev` contains the previous applied action at each of the 12 timestamps. `held` is the actual issued native plan. The signed score is the dot product of `delta` with `axis`. The unsigned bend is its Euclidean length. The three path samples use the current observed plan context and ages up to four controls apart. The auxiliary PCA visualization uses axes fitted to training path points only.

## Interpret the comparison

`normal`, `slow`, and `hold` preserve the original one-query-per-ten-control calendar. Slow advances 0.5 plan positions for four controls. Hold applies zero arm motion and repeats the previous commanded jaw sign for four controls. Both then resume from their attained phase until the next regularly scheduled query. `hold_refresh` adds one new query after the hold, `normal_refresh` adds a query at the same delayed time after ordinary progress, and `refresh_now` queries immediately. Reaching the official goal ends that branch, so realized plan counts and durations can differ.

One physical start is revisited at uniform, quiet and sharp event times. Exact matches require identical whole pre-action simulator state, both camera streams, measured robot state, previous controls and issued plan across all six conditions. Group uncertainty by task and examine the unique reset/tick and within-reset analyses alongside the raw event total. The fork-table comparison measures one intervention. Separate whole-episode pacing rollouts are under `care_study/pacing`.

Training uses short-suite task indices 0–5 on layouts 4, 14 and 27. Validation reuses those instructions on layout 26. Held-out layouts 21 and 43 contain six previously observed short instructions, twelve short instructions excluded from care-return training, and all ten long instructions. The earlier ACT motor also saw familiar short-suite demonstrations. `registration.json`, `roster.json`, `fits/lock.json`, `fits/decision_lock.json`, and the independent pacing decision lock document cohort selection and the source-to-target boundary.

## Distinguish arm, jaw and query timing

The jaw factorial uses two event times from the same reset. One falls before a predicted reversal in the ACT's own issued jaw commands. The other has a steady jaw and the same plan age. Each event has five independent simulator futures: ordinary, half speed on all coordinates, half speed on the arm only, half speed on the jaw only, and hold. The initial plan stays fixed until the next scheduled query. `jaw_factorial/verified_cases.json` records which native arm and gripper commands actually changed, the true named-object held lift, final success and complete physical action/query counts. An event without a predicted reversal does not enter the matched factorial. Its physical start remains counted in `jaw_factorial/summary.json`.

The phase-completion panel uses independent layouts 29 and 44 and one preselected fork per physical start. It crosses four half-speed controls with shifting the first regularly due query two controls later. Every later query returns to its original schedule. Immediately before the next query, the ordinary/grid, slow/grid, ordinary/late and slow/late paths have reached positions 10, 8, 12 and 10 of the held plan. `phase_preserving/summary.json` includes measured progress for every surviving branch and consumes every enrolled case. Neither supplemental experiment trains a motor.

The portable evidence opens at `results.html` inside `care-study-with-phase-confirmation.zip`. Its linked readers include synchronized exterior and wrist images, paid query times, the arm and jaw contrasts, and the phase-completion quartet. `phase_complete_archive_verified.json` records the ZIP digest and disconnected-browser verification. `final_receipt.json` lists independently verified actual trajectories, applied actions and queries across the three experiments. For detailed further analysis, use the native arrays on the research HDD.
