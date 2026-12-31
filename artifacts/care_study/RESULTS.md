# Can visual geometry tell a robot when to act more carefully?

The research proposal is to represent an instruction, camera history and robot feedback as a continuous trajectory in a shared latent space. A change in the direction of that trajectory can signal that the robot should reconsider its current action chunk. This study tested what happens when the actuator uses that signal. The released-policy experiments used a frozen observer of the exterior and wrist cameras; they did not train a new INERTIA encoder or a foundation model from scratch.

**Whole-task readout across 600 distinct starts.** At the five-control planning density, geometric timing solved 581, fixed timing 580, and a direct mixed-state readout 578. At the eight-control cadence, learned pacing and ordinary speed each solved 581.

Two decisions sit inside that question. A robot can slow down while executing the current plan, or ask its policy for a new plan sooner. We tested both in native LIBERO rollouts. Success means the simulator marked the **entire instruction complete** before its time limit.

## Slowing a released π0.5 policy

The motor receives the external and wrist cameras, robot state and instruction. It predicts ten ordered controls. Every eight controls it produces a new plan. Halfway through, a trained readout observes the full 96-dimensional change in the mixed trajectory. It can spend the next four controls executing two commands at half speed. The gripper follows the queued gripper command. The motor, query schedule, task, initial state, noise and deadline are shared with fixed-speed execution.

| Unseen initial placements | Fixed speed | Learned pacing | Rescued | Lost |
|---|---:|---:|---:|---:|
| Primary, 40 instructions × 3 | 119/120 | 118/120 | 0 | 1 |
| Confirmation, 40 × 10 | 384/400 | 385/400 | 6 | 5 |
| Additional replication, 40 × 2 | 78/80 | 78/80 | 1 | 1 |
| **Across the 15 placements** | **581/600** | **581/600** | **7** | **7** |

On the 400-start confirmation, the difference was +0.25 percentage points, with a 95% interval from −1.25 to +2.00 points when resampling the 40 instructions. Fixed speed used 8,174 motor calls and pacing used 8,238. Both queried once every eight controls, and some trajectories ended earlier than others. In the primary panel, random pacing reached 117/120, repeating a pacing schedule from another execution of the same instruction reached 118/120, and a readout using robot state and queued commands reached 119/120.

**The same instruction produced both a rescue and a regression.** On layout 14 of “put both moka pots on the stove,” fixed speed placed one pot. Learned pacing placed both by control 407. On layout 22 the fixed robot finished at 390. Under pacing, the second pot satisfied the stove predicate from controls 269 to 275, then lost it before the first was placed at 485. In a separate loss on layout 47, giving the paced policy 130 additional controls still failed to complete the task. The time extension was a diagnostic outside the benchmark. [Watch layout 14](http://127.0.0.1:8864/moka_layout_14.mp4) · [Watch layout 22](http://127.0.0.1:8864/moka_layout_22.mp4)

## Choosing when to query the motor

This experiment uses the same released motor at full speed. Every ten controls, the policy buys exactly two proposals. The first arrives at the start. For the second it can choose control four, five or six. One trained readout sees the **signed change in direction** of the mixed visual trajectory. The other sees the **current mixed state** of the same width and the same encoder. Both also see the same robot state, its recent change and queued commands. Both learned from 160 verified source decisions, each with early, ordinary and late native futures. Neither receives task-phase annotations.

On the first 120 starts, the geometric rule solved **118**, the direct mixed-state rule **113**, and querying every five controls **112**. Geometry rescued seven starts and lost one against fixed. It rescued five and lost none against the direct readout. The corresponding paired 95% task-bootstrap intervals were 0.0 to +11.7 and +0.8 to +9.2 percentage points. Total calls were 3,805, 3,938 and 3,962 respectively because faster completions consumed fewer blocks. A separate execution of fixed-five solved 113. Initial states matched on all 120 repeats, 116 entire action tapes were bit-identical, and 119 terminal outcomes repeated. [Watch the wine-bottle rescue](http://127.0.0.1:8864/timing_goal_t2_i47.mp4) · [Watch the plate regression](http://127.0.0.1:8864/timing_goal_t5_i5.mp4)

| Same two proposals per ten controls | Fixed five | Geometric turn | Direct mixed state | Schedule from another run |
|---|---:|---:|---:|---:|
| First 120 starts | 112 | **118** | 113 | 116 |
| Independent 400 starts | **388** | 385 | 386 | 387 |
| Additional 80 starts | **80** | 78 | 79 | 78 |
| **Across 600 starts** | **580** | **581** | **578** | **581** |
| Same 80 reserve starts, new action-sampler draw | 77 | 75 | 78 | **79** |

The 400-start confirmation reversed the first result. Geometry gained eight and lost eleven against fixed, and gained seven and lost eight against the direct state readout. Across the 600 distinct starts, geometry's advantage over fixed was **one goal** (+0.17 percentage points, paired instruction interval −1.50 to +2.00). Its advantage over the direct readout was three goals (+0.50 points, −0.83 to +1.83). A second draw of the action sampler on the same 80 reserve placements produced 75 geometric successes against 77 fixed. The schedule control copied the geometric decisions from one calibration rollout of the same instruction and reused those query times on new layouts. It also solved 581/600. The live rule rescued 16 starts and lost 16 against that copied schedule. This control was registered after the first 120 geometric scores and before its 400-start confirmation. The current-turn readout can rescue individual trials, but these data leave its average advantage over a reusable task schedule unestablished.

## Learning corrections to a miniature motor

All three training seeds started from their own existing 38,400-update motor. Each learned variant received another 4,800 updates. Each row was deployed at the same fixed eight-control cadence, with the same 80 starts per seed. “Familiar” refers to instructions represented in the miniature’s training demonstrations. The excluded LIBERO-10 instructions were scored separately.

| Motor | Familiar, 180 executions | Excluded, 60 executions |
|---|---:|---:|
| Starting checkpoint | 50 | 0 |
| Ordinary continued training | **84** | 0 |
| Ordered-action residual | 70 | 0 |
| Residual with sensory forecasting | 75 | 0 |
| Same sensory weights with queued command values hidden | 59 | 0 |

Preserving the queued commands in the trained sensory model rescued 30 starts and lost 14 relative to hiding them, a net +8.9 points with a paired instruction interval of +2.2 to +15.6. Masking a trained input changes its deployment distribution. The separate comparison with ordinary continued training shows that the sensory architecture still trailed by nine familiar goals. Lower action error on demonstrations did not predict better task completion.

Independent replays tracked named objects through finger contact, bilateral grasp, lift and completion. In 155 strictly matched familiar start–seed pairs with interpretable targets, ordinary continuation versus the sensory residual produced contact on 144 versus 141, bilateral grasp on 98 versus 87, and lift on 91 versus 82. Among 30 cases solved only by the ordinary motor, the sensory motor touched but never secured its target on 19. Most of that measured gap appeared between touching and grasping.

## One careful moment versus a policy that repeatedly slows

From 157 strictly matched held-out moments, ordinary execution solved 76 continuations, one half-speed intervention solved 76, and one four-control hold solved 83. Attaching a new query to a hold reduced that to 59. The exact fork audit required matching history, plan, camera images and robot state. Across all 168 enrolled moments, including early completions and imperfect matches, the corresponding counts were 87, 87, 94 and 70. The full turn predicted whether any intervention could change the result at AUROC 0.551, compared with 0.581 for motion and 0.618 for their combined predictor. [Explore the paired six-way futures](http://127.0.0.1:8862/results.html)

Under continuous deployment, the compact motor solved 46/80 with fixed timing and ordinary speed, 41/80 with a half-speed pulse at every opportunity, and 8/80 with repeated holds. Consequence-weighted pacing under fixed timing solved 47, 45 and 43 across three pacing-head fits, each on those same 80 starts. With geometric replanning, the ordinary motor solved 44/80 and weighted pacing solved 34, 26 and 22. A mismatch between elapsed time and the position already executed in the held plan was observable on 22% and 44% of optional geometric decisions in the first two fits. Weighting consequential examples raised the training frequency of rare outcome-changing states: the first seed saw 1,186 such sampled examples in 3,200 draws, versus 351 with uniform sampling. At matched update counts, weighted versus uniform sampling scored 135/240 versus 133/240 under fixed timing, and 82/240 versus 98/240 under geometric timing. Each seed repeated the same 80-start roster. The clock–pace interaction motivated the independent queue correction.

## What the scores cover

Each released-policy panel covers all ten instructions in each of LIBERO-Spatial, Object, Goal and LIBERO-10. The released motor was fine-tuned on LIBERO. These panels test new initial placements with familiar instruction identities. Raw trajectories, task predicates, training checkpoints and replay receipts are archived on the project HDD. The three dedicated RunPod workers were terminated after archival. The original shared worker remained running. The published example sets five controls per query and 50 starts per instruction. Our experiments use their specified subsets, common sampler noise and paired starts. The miniature and released-policy scores have different training exposure. Reported intervals resample instruction identities and retain their paired starts.

## What changed after diagnosing the compact controller

**Actual remaining commands.** After a hold, elapsed time can point to a later gripper command than the one actually being executed. The corrected mixer received the remaining command path at each of its three causal history positions. It preserved the original outputs exactly at normal speed. On 80 independent starts, this changed 351 of 5,168 optional query decisions in shadow evaluation. Deployed live, the old and corrected controllers each solved **38/80**, exchanging three rescues and three losses. Geometry at ordinary speed solved **43/80**. Training with fresh returns from the corrected geometric clock yielded **34/80**, compared with **33/80** using matched fixed-clock source returns. Correct queue bookkeeping changed behavior but did not recover the loss in benchmark score.

**Closing the gripper.** A separate native experiment enrolled 172 moments and ran five physical variants at each. On the 82 exact held-out comparisons, normal execution solved 36, slowing only the arm solved 34, slowing only the gripper solved 36, and slowing both solved 34. In 34 of 41 held-out gripper-reversal cases, the intervention changed the applied gripper sign. The final binary outcome stayed the same on all 82 jaw-only comparisons. A separate 224-trajectory test gave a slowed plan two extra controls before the next query. That restored its intended progress exactly. Among 54 strict matches, the speed-by-query-time interaction was 0.0 points (95% interval −5.45 to +5.45). [Inspect the jaw timings and camera views](http://127.0.0.1:8862/jaw-factorial/index.html) · [Inspect the query-time experiment](http://127.0.0.1:8862/phase-completion/index.html)

**Outcome-trained action corrections.** A miniature controller learned the strength of its ordered action correction from 486 physically executed source futures. In a fresh 90-start familiar cohort, ordinary stock solved 43, a fixed half correction 40, full correction 38, and the plan-aware selector 42. On a separate 36-start cohort with repeated correction opportunities, stock solved 18, full correction 17, the selector 19, and fixed half correction 20. The selector reduced the harm of full-strength correction. The best constant rule still matched or exceeded it. On the released π0.5 motor, stock and source-selected residuals both solved 16/16 in a smaller supplementary panel. Three of six selected coefficients were zero. [Motor evidence and recorded executions](/media/raghav/HardDrive1/ActionTokenisation/care_study/motor/reader/index.html)

## Training on states the paced robot actually reaches

A pacing intervention changes later observations. We collected fresh source trajectories by letting the learned controller run, branching from its actual later states and observing the task outcome after each alternative. Both continued heads saw the same number of updates. One continued on ordinary source states. The other also saw states created by its own earlier interventions.

| Paired native starts | Stock, ordinary fixed timing | Refit on ordinary states | Refit with visited states |
|---|---:|---:|---:|
| Layouts 11 and 41 | 50/80 | 45/80 | **51/80** |
| New replication on layouts 28 and 45 | 48/80 | 48/80 | **50/80** |
| **Both cohorts** | **98/160** | **93/160** | **101/160** |

The visited-state policy gained 12 starts and lost four against the ordinary-data refit (+5.0 percentage points, paired task-bootstrap 95% interval −0.63 to +10.63). It gained ten and lost seven against stock (+1.88 points, −3.75 to +7.50). The direction repeated, while the size of the gain over stock remains uncertain. On the 24 familiar-motor starts per cohort whose *instructions were excluded from pacing-head training*, visited-state versus ordinary-data refits scored 19 versus 14 in the first cohort and 19 versus 18 in the second. [Inspect the fresh replication](/media/raghav/HardDrive1/ActionTokenisation/care_study/pacing/confirmation/reader/index.html)

A separate control copied the learned per-offer pace choices but consumed one queued command each tick, shrinking the arm increments while retaining the nominal gripper sequence. It solved 40/80 against 47/80 for genuine ordered-plan pacing and 46/80 for stock. This is an actuator comparison on the original 80 starts. [Browse the compact actuator evidence](/media/raghav/HardDrive1/ActionTokenisation/care_study/pacing/reader/index.html)

The action motor remained frozen. For the next training run, preserve the ordered program the robot actually executed, collect outcomes on the distribution its own interventions create, and compare with an equally trained stock motor on reserved starts. They leave flagship-scale pretraining and hardware transfer open.

[Machine-readable scores, paired uncertainty and input checksums](benchmarks.json)
