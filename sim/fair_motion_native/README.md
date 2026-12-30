# Native tests of a learned action boundary

The scientific unit is a task, official initial state, model fit, and timing intervention. The principal comparison runs the same trained action generator from the same simulator initial state. One run can choose when to replace its plan from its own arrived observations. Another receives timing from an independent physical rollout of the same instruction on the other layout. Both compute fresh motor commands from their own observations whenever a query is requested.

## Cohorts

| Source file | Enrolled experiment |
|---|---|
| `protocol.json` | Existing shared-motor pilot, new four-policy free-renewal comparison on 40 official tasks and two fresh study layouts, and two physical displacement directions on six named-target tasks |
| `coverage.json` | Six source qualification instructions, three independent fits and three training exposures |
| `cadence_control.json` | Task-balanced mean and shuffled exogenous clock from independently measured source durations |
| `budget_protocol.json` | Equal expected paid-query comparisons from the recorded paths under preregistered abort-at-cap rules |
| `supplement_protocol.json` | Full-width two-view 112-pixel INERTIA comparison and full-dimensional norm cutter with or without boundary gradients |
| `opposite_pulse.json` | Same initial state and instruction, opposite native object displacement, shared action generator with donated clock |
| `online_rate_protocol.json` | Source-only physical threshold calibration for each adaptive 9,600-update seed11 actor, independent source layout26 cost check, both live actors and signed donor at 18/34 |
| `cost_confirmation.py` | Independent 9/39 source-budget replication. The generated lock binds all 320 treatments, existing source weights and thresholds before the first new state |
| `shift_rate.py` | Exploratory source-calibrated clocks on all 24 previously observed shifted cases. Two different signed donors separate the recipient layout and physical displacement sign. Execution is conditional on all original enrollments finishing in time |
| `bridge_native_protocol.json` | Same-resolution, matched head and optimizer comparison reducing only camera backbone width/depth and the necessary input initialization |
| `../fair_motion_study/reserve_protocol.json` | Separate nominal 13/47 replication with an explicit joint-release requirement |

Official scene resets reconstruct the environment, set numeric library/environment seed to zero, apply the prespecified benchmark initialization, and settle ten open-jaw controls. Native control frequency is 20 Hz. The actor receives exterior RGB, wrist RGB, the measured end-effector pose and signed finger positions, previous applied command, and a pooled instruction representation. The exterior and eye-in-hand images are rotated once by the canonical simulator adapter. A model never receives a goal-clause value, object body position, pulse sign, or donor action. Physical counters and goal clauses are read separately after termination.

The matched policies train from 1,183 familiar action demonstrations with 131 source-validation episodes; LIBERO-10 action targets are withheld in these fits. The released v1c initialization has its own pretraining history. A fresh study layout for an actor need not be an unseen layout across the history of public simulator data. Task-identity transfer and longer-horizon difficulty coincide in the LIBERO-10 split.

## Execution and measurement

`campaign.py` runs the main enrolled cases, always using the original released sensor/actor step. `pixel_bridge.py` captures the regional tokens, actual three 96-D plan-conditioned points and scalar score when a choice is eligible. On the first source instruction each instrumented actor is checked against its released step on every actual native observation. The conventional and fixed controls query every ten actions. Free clocks launch at reset and can renew at ages three through twenty. Forced native minimum/maximum ages are represented explicitly in the clock traces. The macroblock pilot has its own distinct two-per-twenty schedule. Its six-step control alternates 6 and 14. The rotated own-duration comparison requires a previously observed complete tape from the same physical start and is a counterfactual mechanism diagnostic.

A trace archive contains `a[T,7]`, `q[T,8]`, `prev[T,7]`, `launch[Q]`, `proposal[Q,20,7]`, `age[T]`, `scores[T]`, full-resolution exterior/wrist digest at each pre-action tick, initial/terminal physics and camera signatures, named physical measurements `[T+1,…]`, and the official final goal. Both photographed views are stored at 64×64 every sixth observation and at terminal time; controls and visual embeddings are captured every tick. The real gripper aperture proxy is `abs(q[...,6]-q[...,7])`. Regional tokens are `[T,17,32]` per view. Tagged candidate scores contain the actual eligibility times and frozen threshold. The literal norm variant uses an all-zero `candidate_axis` placeholder because that policy has no learned directional readout.

`audit.py` independently reconstructs every applied command from its paid proposal and executed age, verifies donor selection, four start signatures, official terminal clauses, and named grasps and held lifts. `stress_audit.py` compares nominal and displaced physical observations and controls through tick22. `statistics.py` retains every valid case, reports gains and losses and resamples whole tasks, keeping seeds and layout pairs together. `clock_evidence.py` evaluates a source-fitted renewal-age hazard and compares physical hand/contact timing to it. Recoverable transport failures restart from atomically acknowledged HDD records.

## Reading results locally

With the HDD study root in `NATIVE`, open `$NATIVE/reader/report.html` for the interpretation and `$NATIVE/reader/index.html` to compare photographs, regional image colors, high-dimensional trajectories and motor-query events. `$NATIVE/reader/tasks.html` maps each instruction, seed and start directly to a pair of photographed runs. These pages open locally with the adjacent assets. `reader/films/index.html` shows self-contained animated two-camera films, selected by a fixed case-ID hash within every observed category of paired outcomes. Every still has a native camera tick. `check_reader.py` exercises the browser controls and the first differing physical query. `$NATIVE/coverage_status.json` enumerates every enrolled cell and missing case. Every scored folder exposes `scores.json`, `trials`, `locks`, and independently checked `audits`; `paired_audit` stores failures as well as exact same-prefix matches. This tree contains no authentication, environment files or provider-specific credentials.

The two donated-clock checks answer different questions. `donor_support.py` reports the number of paid requests beyond the source episode, then evaluates both recipients at the same horizon over which the donor clock was actually observed. `boundary_phase.py` locates the first distinct request relative to named finger contact, grasp, held lift and the first post-pulse camera. `pulse_twins.py` compares all three real paths for the same-scene, opposite-sign treatment, while `shift_sensitivity.py` preserves camera, token, state and control differences at native reset and before displacement.

`pulse_response.py` pairs opposing pulse directions within one live actor, task, layout and fit. Its post-hoc readout measures the first changed observation, mixed state, query and applied command separately. The primary study keeps every physical outcome. The paired onset analysis additionally requires exact pre-pulse cameras, state, actions and schedules. `pulse_camera_figure.py` photographs a fixed-ID-hash example at its actual camera timestamps.

After collections have stopped and the source and target directories are stable, the following command revalidates every raw file, rebuilds the figures and task table, tests the local camera reader in Chromium, and produces a portable ZIP with per-file SHA-256. The independent audit reads the original native reference only to fit the historical pilot's display coordinates. The full raw arrays remain in the HDD native study folder.

```bash
OPENBLAS_NUM_THREADS=1 python sim/fair_motion_native/seal_evidence.py "$NATIVE" \
    --prior-native "$PRIOR_NATIVE" --archive "$NATIVE/../native_evidence.zip"
```
