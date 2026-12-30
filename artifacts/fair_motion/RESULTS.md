# Learning when a robot should request its next action sequence

We tested a motion-based alternative to a fixed planning interval. A policy encodes exterior and wrist images, the instruction and measured robot state into a common representation. Its causal mixer also receives recent history. At each decision the policy can continue the outstanding sequence of motor commands or request a new one. The geometric version makes that choice using a change in direction in its contextual representation.

Two variants answer different questions. The original cutter measures the difference between consecutive unit tangents in the full 96-dimensional space. A fixed threshold converts the bend into a request. Downstream imitation training can reshape the path around that rule. The signed variant also learns which directions of change matter for the current context. A directly trained gate and fixed timing provide controls. The miniature OpenPI experiment uses the same upstream action expert across its arms and a 64-dimensional history token.

[Interactive results](http://127.0.0.1:8855/overview/results.html) · [Paired robot films](http://127.0.0.1:8855/overview/) · [Architecture and camera features](http://127.0.0.1:8855/reader/index.html) · [Research protocol](../../sim/fair_motion_study/analysis_plan.json)

## What the original geometry learned

- **INERTIA distinguishes real motion from a small image nuisance.** After four actual robot controls, the exterior camera features moved farther than they did under a one-pixel diagonal translation on 343/400 held tapes for INERTIA and 127/400 for DINO. The assay spans four held instructions. INERTIA also used fewer effective feature dimensions. This is a specific test of motion selectivity. It does not establish mathematical differentiability or preservation of all task information.
- **Cut placement generalizes to a different action decoder on expert trajectories.** We froze a decoder trained at fixed timing and gave it cut schedules from the fixed-angle mixer. On 40 demonstrations covering ten excluded instructions, its six-axis arm error was **0.09244** with the credited cuts and **0.09690** when the exact intervals were permuted. Stopping gradients at the cutter gave **0.11330** and **0.11215**. The difference in those placement effects was −0.00561, with a 95% instruction-bootstrap interval of [−0.00723, −0.00395]. All ten instructions favored the credited mixer. These tests used three training seeds and 64 permutations per schedule. At each cut the clock saw the expert observation history through the current frame. The independent decoder then used the recorded schedule.
- **Interval order changes closed-loop success.** On 240 real simulator starts, the signed INERTIA motor solved **110** at live cuts, **92** when each episode’s own interval sequence was rotated, and **101** when timing came from the other layout of its instruction. All three spent about 7.3 decoder calls per 100 controls. The same motor solved **125** when asked for a fresh plan every ten controls, at 10.1 calls per 100.
- **The ordinary-angle native test remains small.** The action-credited policy solved 9/16 at its own cut times, 9/16 at another layout’s cut times and 10/16 at fixed ten. This distinguishes the success of the original representation test from the results for the signed variant.

[Inspect a real bend and the full 96-dimensional calculation](http://127.0.0.1:8855/reader/bend/episode_58.pdf) · [Native timing controls](http://127.0.0.1:8855/native/reader/report.html#timing) · [Independent decoder experiment](../../sim/fair_motion_models/literal_cross_remote.py)

## Fair planning budgets

Before physical calibration, the signed policy solved 110/240 and the independently trained fixed policy solved 139/240. The signed model requested 7.33 plans per 100 controls and fixed requested 10.11. We selected a single threshold on six separate native source scenes and checked it on six others. Model weights stayed fixed. These two rows use the same trained seed and different scene layouts.

| Familiar LIBERO instructions | Geometric | Fixed ten | Direct | Geometric versus fixed calls per 100 controls |
|---|---:|---:|---:|---:|
| Layouts 18 and 34 | 44/60 | 44/60 | 43/60 | 10.38 / 10.24 |
| Independent layouts 9 and 39 | 49/60 | 49/60 | 43/60 | 9.90 / 10.31 |

In the original three-seed nominal test, none of the four compact policies solved any of the 60 starts on withheld LIBERO-10. Signed timing touched a requested object nine times, lifted one and newly satisfied zero native goal predicates. Task acquisition was already failing before the final sequence of subtasks.

## Predicting the physical consequences of a chunk

The anticipating motor predicts an ordered sequence of future robot and visual observations under its proposed actions. The mixer can use the difference between predicted and observed state. Training also samples the start and end of demonstrations. All entries below use the same 240 physical starts across three training seeds.

| Whole tasks solved | Earlier conditional flow | Full anticipating model | Same architecture, zero sensory prediction loss | Same architecture, action inputs hidden from sensory predictor |
|---|---:|---:|---:|---:|
| Signed geometric timing | 29 | **69** | 55 | 50 |
| Direct gate | 25 | 61 | 63 | 50 |
| Fixed ten | 34 | 59 | 69 | 53 |

For the geometric policy, the complete package improved success by 16.7 percentage points over earlier flow. The 95% instruction-bootstrap interval was [+8.33, +25.42]. Against the input-blinded sensory predictor, the improvement was 7.9 points [+1.67, +14.17]. These follow-up controls used the same 721,841 parameters, source phases, update count and three seeds. They share the discovery test cohort. Fixed timing also benefited from changing the training package. The sensory loss helped most in the geometric arm.

Fewer requests did not automatically improve latency. On four recorded tapes, the anticipating geometric policy took 2.97 ms per control on an RTX 4090. The fixed policy took 2.71 ms with sensing every tick and 0.36 ms when buffering observations and computing only at known boundaries. Both fixed implementations issued identical commands on the timed tapes.

## Does geometry respond usefully to the particular displacement?

We moved the named object 30 mm before observation 23. The live motor and replay motor received the same displaced images. Replay requested plans at the times that the exact same policy had chosen on the exact same layout under the opposite displacement. After the source recording ended, the replay arm returned to live decisions.

| Paired test, 72 starts each | Live geometric | Same motor, opposite timing | Only live / only replay | Live direct | Direct motor, opposite timing |
|---|---:|---:|---:|---:|---:|
| Discovery, six instructions | 34 | 29 | 5 / 0 | 26 | 26 |
| Same instructions, fresh layouts | 26 | 26 | 6 / 6 | 19 | 18 |
| Six additional instructions, fresh layouts | 15 | 18 | 2 / 5 | 14 | 13 |

The original five rescues spanned all three training seeds. The registered replication on layouts 2 and 45 **did not reproduce a state-specific timing advantage**. The additional instructions had training demonstrations and were new to this disturbance test. These are separate cohorts. Under a different intervention on released π0.5, the geometric motor reacquired 18/21 physically dropped objects with either its live timing or its own clean-scene timing. It completed 35/40 versus 36/40 whole goals.

[See the five-rescue discovery](http://127.0.0.1:8855/overview/displacement-discovery.pdf) · [Watch opposing outcomes on fresh layouts](http://127.0.0.1:8855/overview/?study=Opposite%20displacement%20%C2%B7%20Fresh%20layouts) · [Frozen replication roster](../../sim/fair_motion_flow/tape_replication.json)

## How it compares with π0.5

The practical reference was the released LIBERO π0.5 checkpoint. At fixed eight and fixed ten it solved **154/160** nominal runs at each cadence across two noise draws. Its pretraining and LIBERO exposure differ from those of our miniatures.

On the first 80-start observer test the same released motor achieved 77 goals with live geometric timing, 78 with a live direct gate and 80 with geometric timing borrowed from another layout. We froze the tapes and tested an independent noise draw and two fresh layouts. Both fixed schedules scored **80/80**. Live geometry, live direct, transferred geometry, rotated geometry and transferred direct timing each scored **79/80**. The first perfect transferred schedule did not establish an advantage over regular replanning.

The separate architecture experiment started all arms from identical random tensors in a 17.13M-parameter upstream OpenPI miniature. We checked its stock prefix, mask, flow loss, output-layer gradient and Euler sampler against the upstream implementation. All arms saw the same 1,183 training demonstrations from 30 instructions and the same sampled windows and noise. The 38,400-update extension started from the actual 9,600-update weights and reset optimizer moments identically in every arm.

| Native goals, same 240 starts | Stock π0.5 | Stock + matched ordered-action loss | History + fixed eight | History + direct | History + geometry |
|---|---:|---:|---:|---:|---:|
| 9,600 updates | 9 | 14 | 0 | 3 | 0 |
| 38,400 updates | 51 | 54 | 14 | 11 | 12 |

Within the weaker geometric motor itself, live timing still beat timing borrowed from the other layout **12/240 versus 5/240** at almost identical cost (14.39 versus 14.40 calls per 100 controls). The paired gains and losses were nine and two. At fixed eight, that same motor scored 7/240. A useful schedule and a competitive end-to-end policy are separate results.

Most of the gap had opened by the time the history token was added to a fixed clock. In a second measurement we kept the recorded cameras, measured state, instruction, noise and eight-tick cadence identical. We changed whether the mixer received the demonstrator’s past commands or its own previous predictions. Geometric arm error rose from **0.0665 to 0.1564**. Mixed-fixed rose from 0.0656 to 0.1404. Stock remained at 0.1030. The source replay isolates input dependence. The closed-loop test below uses measured physical motion in place of the issued-command stream.

[Training curves on matched scenes](http://127.0.0.1:8855/pi_mini/learning_curve.pdf) · [Stock equivalence check](../../sim/fair_openpi/parity.py) · [Feedback study design](../../sim/fair_openpi/measured_feedback.json)



## Repairing the upstream history input

We took the actual 38,400-update weights and continued each arm for 4,800 matched updates, using a fresh optimizer for every variant. The alternative history input was measured translation, incremental orientation in SO(3) and change in finger aperture over the preceding control. The policy retained both cameras, measured pose and fingers, the task, and the exact ordered action plan. Across the 24 fits, every arm used the same registered new data and noise sequence as the other arms with its training seed. The physical test used all 40 instructions at fresh layout 27 across three seeds.

| Timing and action decoder | Issued-command history | Measured-motion history |
|---|---:|---:|
| Geometric timing | 12/120 | **17/120** |
| Direct gate | 7/120 | **20/120** |
| Mixed fixed eight | 10/120 | **20/120** |
| Geometric motor forced to fixed eight | 9/120 | **20/120** |

The matched stock continuation solved 38/120 with the original flow loss and 28/120 with the extra ordered-action loss. Geometry gained 4.17 percentage points from measured feedback, with a 95% instruction-bootstrap interval of [−1.67, +10.83]. Direct gained 10.83 points [+3.33, +18.33], and mixed fixed gained 8.33 points [+1.67, +15.83]. Measured-motion geometry made 15.14 calls per 100 controls, against 13.67 for its issued-command version and 12.61 for stock. No arm solved a withheld long instruction. The intervention addresses an actual feedback failure, while the stock architecture retains a clear whole-task lead.

[All individual arms and three training seeds](http://127.0.0.1:8855/feedback_repair/verified.json) · [Watch the same scene with measured and issued-command history](http://127.0.0.1:8855/overview/?study=Upstream%20model%20on%20layout%2027%20%C2%B7%20Issued-command%20history)

## Terminal reward on a shared, competent action motor

We froze the same 9,600-update motor for every clock and collected two actual simulator futures for each source intervention. Eighteen of the 114 fitting interventions on matched histories ended in different goal outcomes. True and masked treatments shared the samples, initialization and 60 optimizer updates. The experiment specified testing step 60 before the new layout was opened. Independent source validation selected the initial clock in both genuine arms.

| New layout 33, 40 starts | Goals | Paid plans | Calls per 100 controls |
|---|---:|---:|---:|
| Fixed ten | 22 | 998 | 10.12 |
| Warm geometric | 20 | 769 | 7.67 |
| Geometric, added reward masked | 24 | 1,101 | 11.66 |
| Geometric, genuine reward | **26** | 1,025 | 10.86 |
| Warm direct | 15 | 785 | 7.28 |
| Direct, added reward masked | 20 | 1,465 | 14.49 |
| Direct, genuine reward | 20 | 1,219 | 12.09 |

The genuine geometric clock gained four starts against fixed and lost none (two-sided exact paired sign test p = 0.125). Against genuine direct it gained six and lost none (p = 0.03125). Against masked geometric training it gained three and lost one (p = 0.625). These are separate, unadjusted comparisons on one layout. All seven failed the ten withheld long instructions. The four extra goals over fixed show that timing can matter with this motor. The masked comparison leaves substantial uncertainty about the extra terminal-reward gradient.

[Per-start outcomes and physical goals](http://127.0.0.1:8855/credit/mature/summary.json) · [Frozen mature-motor study](../../sim/fair_motion_credit/mature_protocol.py)

### Does it repeat on fresh layouts?

We locked the same weights and thresholds, selected two new layouts before seeing them, and evaluated the same 40 instructions on each. Each row uses the same action-producing network. A plan is one paid call to that network.

| Timing rule | Layout 31 | Layout 19 | Total goals | Plans per 100 controls |
|---|---:|---:|---:|---:|
| Geometric, genuine terminal reward | 23/40 | 25/40 | **48/80** | 11.23 |
| Same geometric policy, cut times borrowed from the other layout | 21/40 | 22/40 | 43/80 | 11.27 |
| Fixed every ten controls | 21/40 | 25/40 | 46/80 | 10.12 |
| Geometric, added terminal reward masked | 22/40 | 25/40 | 47/80 | 12.18 |
| Direct replan gate, genuine terminal reward | 20/40 | 23/40 | 43/80 | 12.49 |
| Direct replan gate, added terminal reward masked | 23/40 | 25/40 | **48/80** | 13.97 |

**Where geometry helped.** Applying the current scene’s own cuts rescued seven starts and lost two against borrowing cuts for the same instruction from the other layout. In five of those seven rescues the live policy grasped and lifted the target at least 25 mm and the borrowed schedule missed that lift. Only four instructions had a nonzero net difference across layouts. The exact two-sided instruction-level sign-flip test gave p = 0.125. This is a positive result for scene-dependent timing with a fixed motor at closely matched planning rates.

**What remains open.** Against fixed timing, live geometry gained five starts and lost three (+2.5 percentage points, 95% instruction-bootstrap interval −3.75 to +8.75). With a strict cap of 20 paid calls per episode both solved 46. Masking the new terminal-reward signal cost geometry one goal. All six treatments failed the 20 withheld long-task starts. This experiment establishes neither a reliable reward-training advantage nor superiority to fixed timing on new tasks.

**Research decision.** Keep the full-dimensional, task-conditioned representation and the motor that predicts the entire action sequence. Prioritize getting the motor to acquire and hold the object on withheld tasks. Then repeat the frozen-motor timing comparison with equal hard planning budgets across independent training seeds and previously unseen tasks. The strongest current reason to keep the geometric clock is that changing when the *same* trained motor is queried changes which grasps succeed. The strongest reason to defer a foundation-scale run is the success gap to the stock miniature on matched training.

[Watch the fresh-layout runs](http://127.0.0.1:8854/replication/index.html) · [Paired results, physical events and exact tests](http://127.0.0.1:8855/credit/mature_replication/summary.json) · [Machine-readable results and source hashes](benchmarks.json)
