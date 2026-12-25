# Frozen timing transfer to π0.5-LIBERO

This experiment changes when the robot requests a new ten-action proposal from the public π0.5-LIBERO motor. It keeps the motor weights, language prompt, camera transforms, state normalization and action convention identical across conditions. The released OpenPI example consumes five actions from each proposal by default. The fixed-ten reference here consumes all ten. [Official OpenPI LIBERO example](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py)

| Clock | Actions executed before the next call | Inputs used to choose the time |
| --- | --- | --- |
| Fixed 10 | 10 | Action count |
| Fixed 8 | 8 | Action count |
| Geometry | 5 to 10 | Frozen seed-11 turn score on the enriched trajectory |
| Free | 5 to 10 | Frozen seed-11 scalar score on the enriched trajectory |
| Gripper | 5 to 10 | A change in sign of the previous applied gripper command, with an eight-step fallback |

The four budget-matched clocks make exactly four fresh π0.5 calls per completed 32 actions. A partial final window ends when the simulator reaches its goal or times out. The two trained clocks retain their original weights and validation thresholds. Moving the age-prior center from ten to eight and masking infeasible lengths adapt them to the released motor's ten-action limit. Both learned clocks see the external camera, language-conditioned causal embedding, measured robot state and previous applied command. The foundation motor sees the external camera, wrist camera, current robot state and task instruction at each refresh.

## Native cohorts

Fixed-ten validation covers all ten long-horizon LIBERO-10 instructions at initial-state index 45. The prespecified motor-competence criterion is at least five successes. Two prospective waves use initial-state indices 13 and 39. Each wave covers all ten long-horizon tasks plus tasks 0 and 4 from each of Spatial, Object and Goal. All five policies use the same physical initial state per comparison. The ten long-horizon instructions were held out of clock training. The foundation motor was finetuned on LIBERO.

Each native arm constructs a fresh simulator and settles for ten controls. The runner requires an identical robot/controller fingerprint, external camera, wrist camera and proprioception across arms before the first control. Corresponding planner calls share the same 10-by-32 Gaussian noise regardless of their arrival time. Every applied control is the unmodified action at its recorded position in an actual π0.5 plan.

## Reproduction

The work pod paths are under `/workspace/aktok/multichunk/foundation`. The HDD archive uses `/media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation`. The validated upstream source commit is `215abfb217dbac7d5f1273282331b9b1866c0479`. The asset manifest records the public GCS generation and CRC32C for each checkpoint object.

1. Copy `clock.py`, `native.py`, `openpi_worker.py`, `protocol.py`, `fetch.py` and the repository's `sim/sim_{server,client}.py` to the study's `code/` directory. The runner shares the original native LIBERO environment and baseline anchor from the whole-token experiment.
2. Check out the pinned OpenPI source in `upstream/` and record `git rev-parse HEAD` in `runtime.complete`. Install the official frozen dependencies with Python 3.11. The separate LIBERO Python 3.8 server supplies its own MuJoCo runtime.

   ```bash
   UV_PROJECT_ENVIRONMENT=/tmp/aktok_openpi_venv311 \
     uv sync --frozen --no-dev --python 3.11 --no-install-package gym-aloha --no-install-package mujoco
   ```

3. Run `/tmp/aktok_openpi_venv311/bin/python code/fetch.py` to verify the official model and tokenizer. Run `python code/protocol.py "$PWD"` to seal the cohorts, rules and source digests. `launch.sh` uses an isolated local Unix socket between the official JAX policy and the native rollout driver. The shared-pod launcher waits for the prior C-node shadow experiments to finish.
4. Run `analysis.py <study> --viewer` and `evidence.py <study>` on the archived native traces. `analysis/metrics.json` reports paired wins and losses, cumulative calls, task-cluster bootstrap intervals and exact paired tests. `analysis/viewer.html` follows each arm's native front and wrist cameras at matched simulator times. `analysis/evidence.json` verifies shared action prefixes and records how closely the new plans agree with the suffix discarded at each refresh.

The primary comparison is geometry versus fixed eight on native goal success. The shared foundation motor tests how well a learned clock transfers to a stronger LIBERO policy. Training the foundation motor and clock jointly would require a separate experiment.
