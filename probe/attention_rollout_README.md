# Native attention and replanning experiment

The native experiment measures official LIBERO terminal success under different amounts and timings of computation. Each trajectory runs in a newly constructed task environment. The policy receives the official instruction, two cameras and measured robot state. The simulator supplies the terminal label after execution. The learned refiners use the current wrist and exterior images and the pairs observed two and four controls earlier. Each refiner predicts ten ordered commands from the genuine model proposal. The released π0.5 checkpoint has prior LIBERO exposure. The supervised refinement and selector experiments exclude twelve short-task instructions and all ten long-task instructions from their fitting data.

## Enrollments

| Experiment | States | Conditions |
|---|---:|---|
| Whole-policy depth comparison | 40 instructions × layouts 28 and 45 | Original released policy and 3 trained refinement objectives × 1 or 2 sequential attention passes |
| Independent motor fits | 16 task/layout pairs | The same 6 policies, separately trained with seeds 22 and 33 |
| Source physical forks | 108 fitting and 54 calibration opportunities | Carry the existing plan, apply its cached second refinement, or query the foundation policy again |
| Held physical forks | 88 held-instruction opportunities | All 3 independently executed futures, including cases that ended before the opportunity |
| Live compute curve | 44 held-instruction states | Fixed query intervals of 5, 8 and 10 controls |
| Repeated selectors | The same 44 states | Fixed schedule, direct readout and signed turn for each of 2 possible compute interventions |
| Displacement | 22 held tasks × negative, neutral and positive actuation | All 3 futures after 4 predecision physical controls |
| Common-position and learned temporal selectors | The same 44 repeated-selector states | Two separate geometry/direct pairs using a fresh-query budget of one extra query per 40 controls |

The one-opportunity operation occurs four controls after the last regular query. Carry uses the remainder of the original ten-command proposal. The extra attention operation continues the original query's first-pass cache and executes its corrected remaining slots. Refresh obtains a new proposal using the actual current observations and executes its first four commands. All three then resume the same original fixed-eight calendar. The nominal action history and the corrected/cached queue are recorded independently.

In the repeated setting there is one regular query every ten controls. Every arm inspects the current trajectory at ticks 4, 14, 24 and 34 of a full 40-control block, including the ticks after an intervention has already been chosen. The fixed selector intervenes at tick 14. Learned selectors intervene at the first score above their source-validation price with a mandatory intervention at tick 34. Thus each full block has four inspections and exactly one intervention. An extra-query block spends five real π calls and five refinement passes. An extra-attention block spends four π calls and five refinement passes. Partial terminal blocks contribute their actual deployed costs.

## Evidence

The canonical archive is `attention_motor/native` on the project HDD. Start at `reader/index.html` for synchronized exterior and wrist replay. The viewer pairs identical task/layout IDs and holds the final image if a method solves earlier. Original 256-pixel image SHA-256 values are saved for each control. The display frames sample those cameras every eight controls at reduced resolution. The reached-fork exposure also includes the actual images at the decision.

- `protocol.json`, `runtime_lock.json` and `manifests/*.json` specify enrollments, held-arm source weights, diffusion-noise pairing and actual jobs.
- `forks/<split>/exposed/<id>.npz` contains the arrived observations. Reached cases include nine consecutive stereo RGB frames, their measured states and previous submitted controls, plus the frozen motor's current visual and action tokens. Test endpoints are published only once prediction receipts from two independent selector workstreams are present.
- `raw/<experiment>/<id>__<condition>.npz` stores the official terminal result, all actions, robot states, initial/final fingerprints, per-tick camera digests, proposals, random seeds, update provenance, executed slots, charged passes, inspection ticks and optional event ticks.
- `forks/<split>/rewards.json` contains all enrolled fork triplets. `verified.json` gives registered, reached and strict reached denominators. `sensor_replay.json` independently reconstructs the actual causal readout, including the robot delta and held proposal.
- `scores/<experiment>/cases.json` and `arms.json` report physical outcomes and costs. `scores/contrasts.json` contains paired differences, official rescues/losses and 95% instruction-cluster bootstrap intervals. Fixed5/8/10 costs use actual executed control lengths. `calendar_audit.json` checks commands and sensors before the first differing live decision.
- `producer/` captures the executable simulator, official weight manifest, interpreter and library versions. `sentinel.json` records the historical cross-device control and `sentinel_same_device.json` the independent same-device repeat. `native_sha256.json` and `verified.json` certify the physical archive before the scoped worker termination recorded in `closed.json`.

## Reproduction

Run from the repository root. `attention_rollout_protocol.py` creates an immutable enrollment. `attention_rollout_setup.sh` stages the published LIBERO and OpenPI releases on a dedicated worker with a real rendering backend. `attention_rollout_server.py` adds one read-only official success query to the existing simulator server. `attention_rollout_pi.py` serves the genuine model on a process-local Unix socket with a fresh deterministic diffusion-noise array for each task, layout and absolute query tick. The emitted native actuator vector is sent through the original simulator interface.

The primary actor checkpoint and adjacent receipt are loaded by `attention_motor.Refiner.load`. The rollout sets the exact official language once per episode. Standard launches call `begin` with the actual two-camera history, robot vector and official ten-action proposal. `finish` takes the cached first-pass values from the same query. `attention_rollout_jobs.py` freezes the complete roster and the actual producer and checkpoint content hashes before execution. Historical stock and same-device reconciliation run without a refinement checkpoint. Return-trained primary, rolling and end-to-end selectors each require independent source-weight verification before their own live release.

`attention_rollout_mirror.py` copies complete outcomes from source cohorts and sensor-only observations from unopened target cohorts. `attention_rollout_watch.py` checks submitted controls against their actual proposal/slot, counts all executed model operations, validates the fork state and inspects paired method differences. `attention_rollout_close.py verify` requires all enrollments and checksums. Its separate `retire` operation acts only on the dedicated worker in the study receipt.

## Blinded archival and worker closeout

The independent source-coverage study added a second release condition for the layout-32 perturbation cohort before its simulations began. Its outcomes remain private until both the selector decision receipt and `native/disturbed_extra_release.json` authorize scoring. If the other study is still running, the native worker can retire after verifying the complete encrypted HDD copy. The OpenSSL CMS recipient certificate is the only key material staged remotely. The decryption key stays under the local HDD's restricted `embargo_key` directory and is excluded from software and reader bundles.

`sealed/<stage>/verified.json` records every remote scientific-file digest and local ciphertext digest. `preserved.json` identifies which stages were still blind at resource release, and `worker/worker_retired.json` requires the allocation provider to report the named temporary worker absent. Decryption and independent terminal scoring can then finish on the local host using the predeclared decision locks. `primary_verified.json` and `NATIVE_RESULTS.md` report the original efficacy study separately, so a later source-coverage test cannot delay its publication.
