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

## Frozen-clock result

The official fixed-ten motor solved all ten validation instructions. The prospective panel covered 16 instructions at two new initial states. Every one of the 32 paired starts passed physical, two-camera, shared-noise and common-action-prefix checks.

| Clock | Native goals / 32 | Planner calls | Executed controls |
| --- | ---: | ---: | ---: |
| Fixed ten | 27 | 754 | 7,421 |
| Fixed eight | 31 | 842 | 6,608 |
| Geometry | 32 | 849 | 6,698 |
| Free scalar | 29 | 941 | 7,415 |
| Previous gripper command | 29 | 862 | 6,763 |

Geometry beat fixed eight on one start and lost on zero. The instruction-cluster bootstrap interval for the success difference was 0 to +9.375 percentage points, with exact paired *p* = 1.00. Against the free scalar, geometry gained three starts and lost on zero, an interval of 0 to +25 points and *p* = .25. All three discordances occurred on long-horizon tasks. Geometry and fixed eight took a median difference of two controls among their common successes, with geometry taking longer. The full prospective rollout averaged 44.8 ms per executed control for geometry and 31.2 ms for fixed eight, including simulation, inference, transport and trace writes. A held-out task panel can test whether the observed success difference persists across instructions.

The five-to-ten-action variation was genuine. Of 817 finished geometric chunks followed by another plan, 691 had a duration other than eight, including 133 five-action chunks. The gripper, free, geometric and fixed-eight policies made the same four calls in every completed 32-control interval. Total calls also reflect episode length and the partially executed final interval.

Open the [local camera replay](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/analysis/viewer.html>) for the full outcome table, real external and wrist frames, and the exact launch strip. The [paired metrics](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/analysis/metrics.json>) and [action-prefix audit](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/analysis/evidence.json>) are archived separately. Additional 5090s reproduced all 27 full proposals, 264 applied controls and sampled camera frames in a common official-motor sentinel.

The budget also dictates many individual launches. Replaying all 6,698 geometric decisions reproduced each recorded query. Of 849 launches, 226 started a 32-control interval and 306 were required by interval or motor-horizon limits. The learned score requested the other 317 while waiting remained feasible. At 2,020 additional opportunities, the score selected another control from the current plan. Replacing the score with a constant median measured on other instructions changed 433 immediate decisions while holding controller history fixed. This measures sensitivity to the evidence inside the clock. The physical donor-clock experiment measures the consequence of using another episode’s timing. [Per-instruction clock audit](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/analysis/clock_evidence.json>)

In the bowl-on-cabinet trial, the geometry head called for fresh motor plans at controls 38 and 44. At control 54 the ten-action limit required the next query. The robot completed the task at control 76. The [goal-camera figure](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/analysis/clock_decisions.pdf>) aligns those launches with external and wrist observations from execution.

A further 5090 isolated a numerical deployment condition. Using the frozen dependencies, public checkpoint, scene, dual-camera inputs and seed, its locally compiled XLA executable changed the first proposed action by up to 0.002929 and completed the task in 256 controls. Loading the original worker’s archived executable and autotuning cache on that same device reproduced all 27 full proposals, all 264 controls and every sampled camera exactly. The scoped simulator, assets and encoder comparison covered 2,242 matching files. The paired contact-fork experiment on that worker uses the verified numerical path. [Cold and matched compilation evidence](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/devices/e/compilation_path_check.json>)

A retrospective pairwise audit compared all ten pairs of the five original controllers on all 32 starts. Before their first different query times, their complete shared π0.5 proposals (693), applied commands (5,558), measured state vectors (5,874) and recorded front/wrist frame pairs (967) agreed exactly. The same physical step can appear in several comparisons. [All 320 common-prefix checks](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/analysis/common_prefix_audit.json>)

## Upstream replanning reference

The upstream LIBERO example executes five controls from each ten-action prediction. A separate native run of this cadence solved 30/32 starts, including 18/20 long-horizon and 12/12 familiar starts. It used 1,382 motor calls over 6,854 controls. The geometric clock solved all 32 with 849 calls. Both extra successes came from the same instruction, placing both moka pots on the stove. The paired success difference was +6.25 percentage points, with an instruction-cluster bootstrap interval of 0 to +18.75. Fixed five has its own larger planner budget. Its steady median query latency was 81.88 ms, and its measured active wall time was 39.77 ms per control versus 44.8 ms for geometry, which also runs a visual mixer every control. All 160 original-vs-five common-prefix checks passed. [External reference outcomes](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/reference5/metrics.json>) · [Prefix and cost measurements](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/reference5/prefix_audit.json>)

## Does this particular starting scene determine the useful timing?

A separate native control borrowed its entire timing sequence from the other registered initialization of the same instruction. It reused complete 32-control intervals in their recorded order and cycled them when the recipient outlasted the donor. At each donated query the motor still observed the recipient robot and its real cameras. This preserves task-matched rhythms and removes current-episode input to the timing decision.

The online geometric head solved 32/32, the borrowed rhythm solved 31/32, and fixed eight solved 31/32. The borrowed rhythm solved the bowl-on-cabinet scene that defeated fixed eight. It failed the first initialization of the two-moka-pot task, which both other clocks solved. Online geometry gained one paired success and lost zero to the borrowed rhythm, a +3.125-point difference with a task-cluster bootstrap interval of 0 to +9.375 points and exact paired *p* = 1.00. The result supports one episode-specific advantage while showing how much this motor accomplishes under time patterns borrowed from the same task. All 64 shared-prefix comparisons agreed on the native state, applied controls, plans and sampled paired cameras. [Synchronized native camera viewer](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/donor_clock/viewer.html>) · [Paired outcomes](</media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation/donor_clock/metrics.json>)
