# Can a fresh ACT proposal recover a disrupted grasp?

The frozen actor proposes 20 ordered commands for a robot that normally executes ten. Halfway through the committed ten, the robot can already see its hand closing. One branch executes the remaining five commands. A second reads the robot's current observation history, calls the **same actor**, executes five commands from this fresh proposal, then returns to the common ten-step cadence. Two such opportunities are tested. A separate pair of branches invokes a supplied task-specific recovery controller at either opportunity. Each rollout ends at the native LIBERO success predicate or its suite horizon.

| Intervention | Information and support | Additional ACT calls |
|---|---|---|
| Carry | Exterior image, hand pose, measured fingers, previous applied action, instruction | None |
| Fresh at either opportunity | Same ACT, with all measurements up to the actual decision | One if eligible |
| Supplied recovery | Stored task-specific source image and target mask, camera calibration, demonstrated hand poses, reference commands and annotated source phases. Online reference registration uses the current image and measured hand pose. | No further ACT proposals after diversion |

The simulator introduces a nominal condition, two physical position offsets, reduced friction and a slip impulse. Position/force changes affect the named object. These hidden variables never enter the ACT. The source fallback opportunities and reference assistance grant access to one demonstration of each registered instruction, including instructions held out from the recovery readout. The old ACT was trained on the short suites. Its original training excluded the long benchmark.

Each branch starts from an independently reconstructed state and replays the *actual* reference motor actions until the fork. We store simulation-state, measured robot-state and both image hashes at each tick. Each source file contains dense pre-action camera features, pose, preceding applied control and the command actually executed. The held-out data publishes only causal observed histories for gate fitting and keeps terminal branch outcomes separate. The native camera renders 256×256. Recovery uses the historical 128px observation scale before source registration.

## Reproduction

1. Run `design.py REFERENCE_INPUTS BIDI_CHECKPOINT HDD_STUDY_ROOT` to register the full split.
2. Stage the original reference package under `reference/`, ACT source under `actor/`, camera/CLIP inputs under `inputs/`, the checkpoint as `bidi_11.pt`, and this directory under `study/`. Set `RECOVERY_INTEGRATION` and `INERTIA_V1C` on the worker.
3. The local `relay.py HDD_STUDY_ROOT ssh ... 'python -u study/driver.py --width 7 --parity'` runs native physics and the GPU policy on the worker and validates each byte stream before writing to the HDD. The worker retains only the small static inputs and its own native sockets.
4. Run `verify.py HDD_STUDY_ROOT source` and `verify.py HDD_STUDY_ROOT test` for command/prefix and artifact integrity checks. Neither verifier reads terminal rewards.

The registry and data distinguish the short motor's physical execution from supplied reference assistance. A useful recovery button does not by itself establish that a new proposal from the original ACT can recover.
