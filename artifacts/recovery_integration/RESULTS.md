# Can a robot policy learn when and how to retry?

We study a goal-conditioned robot policy whose mixed observation trajectory can turn when its current action plan needs to change. A retry gives that decision a physical consequence. Finishing the full LIBERO instruction is the primary outcome. A detected grasp or a lifted object can explain a result, but neither is a substitute for finishing.

[Open the local interactive study](http://127.0.0.1:8852/) · [Download the offline viewer](/media/raghav/HardDrive1/ActionTokenisation/recovery_integration/recovery-study.zip)

## The matched comparison in one minute

- **Recovery is learnable.** The compact policy with an outcome-trained geometric clock and learned recovery action finished 31/90 starts. The same ACT without the explicit recovery option finished 24. The learned option could physically reacquire the target after a missed grasp.
- **The released policy won the ordinary head-to-head.** With the same initial states and ten controls per plan, π0.5 finished 70/90. Giving both actors the same forced early reference-assisted retry increased ACT to 48 and reduced π0.5 to 56.
- **Geometry has a demanding comparator.** The original direct gate finished 27/90 with the learned motor. A richer direct head selected 31 successful futures. A source-only fixed schedule per instruction selected 32. All four choices use the same recovery behavior. The current data support the recovery capability and motivate a stricter test of state-specific timing.

- **The original advantage did not carry through a fresh single-opportunity test.** On 54 new starts the ordinary actor finished 12. With the broader recovery motor and the frozen signed gate, the two independent training runs finished 11 and 12. A schedule per instruction also finished 11 and 12. A reference-assisted early recovery could finish 24 of these starts. The learned motor and its chance to intervene both matter. [Compare the two training runs](http://127.0.0.1:8852/coverage-comparison/index.html)

[See a beneficial turn and a harmful turn](http://127.0.0.1:8852/persistent-option/geometry/two_real_turns.pdf) · [Download a synchronized Rerun recording of three native cases](http://127.0.0.1:8852/rollouts/integrated-policy.rrd)

## Where the older retry acquired its advantage

All five controllers started from the same scene, issued the same commands before the decision, and experienced the same imposed disturbance. The recovery motor had access to the original successful task demonstration and its annotated grasp phase. An extra source object mask was supplied for the visual registration test. The 90 fresh starts cover nine instructions, two initial layouts and five conditions.

| Controller | Completed on earlier starts | Completed on fresh starts |
|---|---:|---:|
| Continue replaying the source commands | 24/90 | 22/90 |
| Track the remaining reference path with hand-pose feedback | 25/90 | 25/90 |
| Also use the current image to correct the forward path | 24/90 | 27/90 |
| Reopen, retract and restart the grasp phase with hand-pose feedback | 38/90 | 34/90 |
| Restart and use the current image to retarget the grasp | 47/90 | **50/90** |

On the fresh starts, restarting a visually corrected path rescued 23 cases and spoiled zero relative to continuing the visually corrected path. Adding vision to the restarted path rescued 19 and spoiled three. The physical comparison singles out two ingredients a learned policy could acquire. This experiment uses a prerecorded starting sequence. The ordinary ACT and released π0.5 comparisons use closed-loop policies with repeated new observations. [Inspect the paired rollouts](http://127.0.0.1:8852/mechanism/index.html)

## How much visual targeting could be learned?

The next study kept the reference trajectory, source grasp phase, camera calibration and motor the same for every branch. On a separate set of 90 starts, the learner used the source photo, planned hand position and live exterior image to select a horizontal correction to the remaining physical path. It received no object mask at execution.

| Target selection | Training instructions, fresh layouts | Three additional instructions, fresh layouts | Total |
|---|---:|---:|---:|
| Zero shift | 23/60 | 18/30 | 41/90 |
| Fixed spatial attention around the planned hand | 24/60 | 19/30 | 43/90 |
| Learned attention trained to imitate the annotated offset | 30/60 | 19/30 | 49/90 |
| Learned attention trained from the outcomes of both source alternatives | **31/60** | 19/30 | **50/90** |
| Annotated source object mask | 33/60 | 21/30 | 54/90 |

Eight of the nine net gains over zero shift came on represented instructions. The simplest learned variant rescued seven and spoiled one relative to fixed attention. Learning from the terminal outcomes added one more completion on these starts. Every evaluated instruction still supplied a successful reference demonstration. [Watch the five targeting methods](http://127.0.0.1:8852/alignment/index.html)

## Does tracking ACT's own forecast improve execution?

The compact ACT emitted 20 ordered commands and replanned every ten ticks. On 36 different starts we let the controller correct its translation inside each chunk toward ACT's learned hand-path forecast. Stock ACT finished 9/36, a controller using actual hand displacement finished 6/36, and a controller using predicted displacement finished 0/36. Actual feedback reduced the mean path error from 11.52 to 8.84 mm while reducing full task success. The target was an estimate of what the actor would usually do. Following it more accurately gave the robot little guidance about what to do after a failed grasp. [Inspect each start and its path corrections](http://127.0.0.1:8852/self-tracking/index.html)

## What changes when the policy can choose to retry?

The compact frozen ACT actually acted in each of these 90 scenes. It received a new observation every tick and normally issued a fresh plan every ten ticks. We measured five real continuations for every start. Each learned timing rule could keep the existing commitments, intervene at the first opportunity, or wait for the second. The source-trained clock predictions were sealed before opening the target outcomes.

| Decision rule | Ask ACT for a fresh chunk | Invoke the supplied regrasp |
|---|---:|---:|
| Never intervene | 24/90 | 24/90 |
| Always intervene early | 22/90 | 48/90 |
| Always intervene late | 25/90 | 32/90 |
| Full-dimensional signed turn | 22/90 | **50/90** |
| Matched direct gate | 22/90 | **50/90** |
| Finger/wrist history only | 25/90 | 48/90 |
| Signed turn with planned command values hidden | 22/90 | 45/90 |
| Best of the three measured futures, chosen with hindsight | 27/90 | 55/90 |

Relative to ordinary execution, geometry plus the supplied regrasp rescued 28 starts and spoiled two. Geometry and the direct gate exchanged one win apiece. A fixed choice per source instruction also achieved 50. When the alternative was another ordinary ACT plan, timing changed only eight of the 90 terminal outcomes across all available choices. With the physically distinct recovery motor, 49 starts were sensitive to the choice. This is the clearest reason to train a recovery action jointly with the timing mechanism. [Inspect the measured camera history and full-dimensional clock](http://127.0.0.1:8852/turns-test/index.html)

## Can the learned recovery choose a time without a task-phase hint?

Here the robot could activate a learned recovery intention at ticks 15, 35, 55, 75 or 95. Those five times were identical for every instruction. The active intention conditioned ACT's ordered commands on the current image, robot state, instruction and the state observed at activation. It needed no reference image or object mask to move. The timing heads saw 12 source starts. Evaluation used one further layout, nine instructions, and ordinary and displaced object positions for each.

| Deployment | Goals | Elective switches |
|---|---:|---:|
| Ordinary ACT | 6/18 | 0 |
| Geometric timing and learned recovery | 3/18 | 12 |
| Direct timing and learned recovery | 5/18 | 16 |
| Best measured future per start, in hindsight | 10/18 | — |

The full online runs reproduced all 36 sealed choices and terminal outcomes. Both trained clocks picked the same time for the ordinary and displaced version of each of the nine instructions. A learned intention created four attainable gains over ordinary ACT. Neither clock realized a net gain under this twelve-start training regime. [Replay the five candidate times and both live policies](http://127.0.0.1:8852/phase-grid/index.html)

## Does ordinary π0.5 beat our miniature policy?

Yes on this panel. We ran the released π0.5-LIBERO checkpoint on the same 90 initializations, instructions, disturbances and simulator horizons. All 90 initial simulator states, robot readings, exterior views and wrist views matched exactly across the two hosts. π0.5 uses both cameras and far greater pretraining. Each base policy retained its normal observation inputs. The fixed-ten comparison matches the planning cadence.

| Acting policy | Ordinary, ten controls per plan | Force the same early retry | Force the same late retry | Let a source-trained finger/wrist gate choose |
|---|---:|---:|---:|---:|
| Compact ACT | 24/90 | 48/90 | 32/90 | 48/90 |
| Released π0.5-LIBERO | **70/90** | 56/90 | 43/90 | **70/90** |

At five controls per plan π0.5 completed 68/90. At ten it completed 17/18 ordinary and 53/72 disturbed starts. At matched cadence its ordinary policy solved 47 starts the compact ACT missed, and missed one ACT solved. Always forcing the early common retry rescued five π0.5 failures and spoiled 19 ordinary successes. When calibrated on π0.5's own 60 source starts, the finger/wrist gate elected zero retries on the 90 target starts. Its hindsight ceiling with the supplied retry was 77. Both policies can use the same recovery maneuver. The stronger ordinary policy has a different set of failures and a higher cost for interrupting a sound plan. [Watch the released model act](http://127.0.0.1:8852/foundation-recovery/index.html)

### Can a policy retry without an explicit retry command?

Yes. In the ordinary π0.5 rollouts, we found 13 starts with this sequence in the actual controls and simulator contacts: a sustained grasp on the named object, loss of that grasp, an open–close sequence, a second sustained grasp, and a held lift above 25 mm. Eleven of those 13 finished the task. The same detector found zero such episodes for the ordinary compact ACT and nine for its learned recovery policy, seven of which finished. A deliberate placement and subsequent pickup can also satisfy this definition. On the instruction to put a black bowl in the bottom drawer and close it, after an imposed slip, ordinary π0.5 lost the grasp at tick 101, grasped the target again at 150, lifted it at 156 and finished. [See both cameras and the measured event ticks](http://127.0.0.1:8852/regrasp/index.html)

On the same 90 cases, ordinary π0.5 and our integrated policy both finished 30. Only π0.5 finished 40, only our policy finished one, and neither finished 19. The single success unique to our integrated policy was also solved by ordinary ACT. All 12 successes that learned geometric recovery added over ordinary ACT were already solved by ordinary π0.5. These results establish an improvement to our compact actor and identify the remaining head-to-head gap.

## Does a timing rule transfer between ACT and π0.5?

The same frozen INERTIA encoder and 192-dimensional mixer observed both policies' actual camera histories, robot readings, actions and instructions. We restricted each clock to the ten physically committed commands so that ACT's longer forecasts gave it no extra inputs. Separate three-seed clocks trained on 60 starts from each acting policy. A frozen clock then selected one of three physically measured futures for each new start.

| Train timing on | Act with | Ordinary | Global signed turn | Direct gate |
|---|---|---:|---:|---:|
| ACT | ACT | 24/90 | 51/90 | 50/90 |
| ACT | π0.5 | 70/90 | 58/90 | 63/90 |
| π0.5 | ACT | 24/90 | 24/90 | 33/90 |
| π0.5 | π0.5 | 70/90 | 70/90 | 67/90 |

In the original ACT study its clock could observe the uncommitted second half of a 20-action forecast. Limiting both models to the physically committed ten changes ACT's signed result from 50 to 51. Transferring the clock in either direction failed to improve the recipient's ordinary success with geometric timing. This is direct evidence that the payoff for the same recovery action depends on the base policy. [Inspect each decision and its physical result](http://127.0.0.1:8852/transfer/index.html)

## Did testing bends in every direction change the result?

The original signed gate can use all 192 coordinates, but its last operation projects the turn onto one common source direction. We also tested the original fixed-cut hypothesis explicitly. In one model every bend contributes through its full Euclidean norm. In a second the instruction and committed plan weight the signed and squared change on every coordinate. Only the latter learns a boundary readout. Its direct control has exactly the same 172,864 trainable parameters and reads the current state. All heads received measured outcome gradients through the mixer.

| Source → acting policy | Fixed full-space curvature | Contextual turn | Matched contextual direct |
|---|---:|---:|---:|
| ACT → ACT | 50/90 | 42/90 | 50/90 |
| ACT → π0.5 | 56/90 | 56/90 | 64/90 |
| π0.5 → ACT | 29/90 | 28/90 | 43/90 |
| π0.5 → π0.5 | 70/90 | 69/90 | 63/90 |

The fixed all-directions cutter equaled ordinary π0.5 on its own distribution, with 18 recovery requests. Fitting the same cutter on ACT and transferring it to π0.5 triggered 89 requests and lost 14 completions against ordinary π0.5. The additional designs were registered after the first ACT/reference comparison was known. The π0.5 decisions were sealed before opening that policy's target outcomes. [Compare all directional readouts](http://127.0.0.1:8852/curvature/index.html)

## Can the robot learn the recovery action itself?

The learned intention uses the same frozen ACT decoder. Switching on the intention changes its action queries and predicts a corrective residual, then the policy continues to generate ordered 20-action plans from live observations. The ongoing plan, instruction, robot state, previous command and observation at activation are available to it. The motor receives no reference trajectory, source object mask or object pose at execution. The experiment supplies two entry opportunities, including the existing source-phase fallback. The source teacher used annotations to collect 55 successful corrective trajectories on 32 starts across four instructions.

On 90 fresh starts, ordinary ACT completed 24 tasks and lifted the target on 28. Always activating the learned option early completed 16 and lifted 24. Late activation completed 20 and lifted 38. **The late learned option completed 13 runs the ordinary policy missed, and lost 17 it would have finished.** Among the 40 starts on the four instructions that actually supplied corrective training actions, completions rose from 14 to 19. Among 20 on two enrolled instructions that supplied zero successful corrective actions, completions fell from 6 to 1. On the 30 additional-instruction starts, they fell from 4 to 0.

The native simulator recorded a new bilateral grasp and at least 25 mm of lift after an observed loss of grasp on 22 late learned-option runs, four ordinary runs, six ordinary ACT requeries and 47 supplied-reference runs. Among 68 late opportunities with an empty hand, the learned option improved full completions from 6 to 11. Among 22 with the named object already held, it reduced completions from 18 to 9. These hidden simulator measurements explain the outcome and were unavailable to the learned policy. On 37 of the 55 successful teaching forks, the next corrective gripper action was opposite to the next already-committed ACT gripper command, despite exactly the same observed prefix.

### The integrated geometric policy

Both clocks were trained on the goals produced by this learned recovery motor. We then executed them in fresh simulators throughout the episode. They shared the same camera, mixer, motor, opportunity rule, initial states and intervention budget.

| Live policy | Elective recoveries | Full goals | True held lifts |
|---|---:|---:|---:|
| Ordinary ACT | 0 | 24/90 | 28/90 |
| Always activate the learned option early | 90 | 16/90 | 24/90 |
| Always activate it late | 90 | 20/90 | 38/90 |
| Matched direct gate | 75 | 27/90 | 37/90 |
| Signed geometric gate | **57** | **31/90** | **39/90** |

Signed timing rescued 12 originally failed starts and lost five ordinary successes. Against the original direct head it rescued six and lost two. The nine-instruction paired bootstrap interval for that difference is 0 to +11.1 percentage points. On the four instructions with positive corrective teaching, signed and direct completed 25 and 21 out of 40. On the two enrolled instructions without such teaching they both completed 6/20. On the three instructions withheld from recovery training, both completed 0/30. The measured early and late options never solved a case in this last group. Even hindsight could only preserve the four ordinary completions by declining recovery.

Two controls narrow the result. Randomly assigning the same geometric clock decisions within each instruction yielded 29.32 expected completions, with a 95% permutation range of 27–32. A richer direct comparator selected 31 successful futures, equaling the original geometric gate. The fixed all-directions cutter selected 27 and the contextual turn selected 29. All three additional heads were frozen before opening these target outcomes. This supports a working learned-recovery policy, with an advantage over its original direct comparator concentrated in the instructions where corrective actions were taught. [Compare the full-dimensional readouts](http://127.0.0.1:8852/curvature/index.html)

One additional control chose a single early, late or continue schedule for each source instruction using its ten independent calibration starts. An unfamiliar instruction received the global source-best schedule. This lookup selected 32/90 successful futures with 60 recoveries. The signed clock chose a different schedule on 35 starts, gained zero full goals against the lookup and lost one. The comparator was proposed after the aggregate result was known and used only source outcomes for its actual choices. Its strong result makes the evidence for instance-specific timing weak on this panel. [Inspect all 90 starts and both live policies](http://127.0.0.1:8852/persistent-option/index.html)

## Can the encoder already see whether the robot holds the target?

We froze readouts on 120 source starts and used simulator grasp truth only as a diagnostic label. They never controlled a rollout. On the first 90 test starts, comparing positive and negative cases within the same instruction gave an AUROC of 0.82 for the current exterior image vector, 0.89 for the latest mixed state, 0.63 for its full-dimensional signed turn, 0.87 for measured finger/wrist history and 0.50 for instruction and time. There were 114 within-instruction positive–negative pairs across five instructions with both labels. This exploratory result supports the intuition that the camera already contains grasp evidence and the mixer can preserve it. Knowing the grasp state still leaves the question of which available action improves the complete task. [Inspect the observations and held-target labels](http://127.0.0.1:8852/visibility/index.html)

On 54 further starts the same 120-source readouts made predictions before the simulator grasp labels were opened. Twelve starts had an actual bilateral grasp at the late opportunity. There were 42 within-instruction positive–negative pairs across six instructions. Their image, mixed state, turn, finger-history and instruction/time AUROCs were respectively 0.79, 0.93, 0.67, 0.76 and 0.50. The task-cluster interval for the overall mixed-minus-image AUROC difference included zero. On the three recovery-withheld instructions there were only four positives. Taken together, both panels show grasp information in the mixed state; they leave open whether a turn tells the policy which action to take.

## Does calibrating timing for the corrected ACT motor help?

Ordinary and corrected motors trained on the same history inputs and optimization budget. Where recovery called for a different action, the corrected motor imitated it more closely. For the first matched training seed, ordinary and corrected fixed-cadence policies both completed 25/90, exchanging five gains and five losses. The original model completed 24/90. With two additional independent fits of both fixed-cadence actors, ordinary versus corrected full tasks were 21 versus 29 for seed 22, and 23 versus 28 for seed 33. Across the three fits the totals were 69 versus 82 out of 270 rollouts, all evaluated on the same 90 scene starts. Held lifts were 81 versus 87. The nine-instruction clustered 95% interval for the full-task difference was −1.1 to +14.4 percentage points. Corrective teaching can help an ordinary fixed-cadence competitor as well. On the three recovery-withheld instructions both versions finished the exact same 12/90 runs. The four positively taught instructions supplied 14 net gains, offset by one loss across the two enrolled without successful corrective teaching.

On 45 further matched starts we reissued the exact old 20-command plan and compared it with a fresh ACT call and uninterrupted execution. Early, the three completed 8, 10 and 12 respectively. Late, all three completed the same 12 starts despite differing applied actions. This control isolates how much the original motor gained from observing the changed scene at the tested time.

A separate study measured the corrected motor's ordinary, early-requery and late-requery returns on its own 60 source and 45 fresh target starts. Ordinary completed 11/45, always early 13, always late 13, geometric timing 13 and a direct gate trained on those returns 15. The direct gate captured all four attainable gains. It chose the same time for all five conditions of eight out of nine instructions. A source-only fixed schedule per instruction achieved either 13 or 15 depending on how source ties were broken. This isolates an effect of action generation on timing credit while leaving the benefit of scene-specific geometry unestablished. [Inspect the executed futures](http://127.0.0.1:8852/same-actuator/index.html)

## How we tested whether missing corrective demonstrations explain the losses

The first learned motor received 55 successful corrective suffixes containing 8,405 applied actions. Two further motors each received the original 55 plus 36 more trajectories. Both kept the same 450,712 trainable parameters, seed, 2,600 updates, minibatch and losses on the full ordered action sequence. One added nine episodes per instruction on the original four. The broader set shares 22 of those 36 and replaces 14 with 12 demonstrations of the pot-and-stove task and two of a previously unsupported spatial task. The resulting training sets contain 13,830 and 13,201 applied actions respectively.

We verified all 50 unique added demonstrations against their native archive. All 10,537 applied commands reproduced their measured trajectories and terminal goals. Both camera views matched on every one of the 1,394 sampled frames. Re-rendering at the acting policy's 256-pixel resolution reproduced every simulator state from the 128-pixel archival reconstruction. The prospective test uses 54 starts on two further layouts, three conditions and all nine instructions. All three learned motors get the same late opportunity and ordinary ACT provides the fourth control.

On seed 11, ordinary ACT finished 12/54. Forced late entry finished 7/54 with the original motor, 5/54 with the extra examples on four instructions and 7/54 with the broader six-instruction set. All seven successes for the broader set came from the original four instructions. It finished 0/12 on the two newly taught instructions and 0/18 on the three withheld instructions. Its 19 held lifts exceeded the 16 for ordinary ACT. The matched command, robot state, physics and two-camera prefixes were identical on every branch.

We also froze the original selectors for this single late opportunity before inspecting target outcomes. With the original motor the signed turn selected 11/54 goals, the direct gate 10 and a schedule per instruction 13. With the broader motor those counts were 11, 10 and 11. The signed clock chose 30 retries, the direct gate 42, and the schedule 36. These are the outcomes of the selected physical branches. The earlier 90-start panel allowed both early and late entry. [Watch the training-coverage comparison](http://127.0.0.1:8852/coverage/index.html)

### Did that result survive independent training?

We retrained all three recovery motors with another initialization and new minibatch draws, replaying all four branches on all 54 scenes. The 54 ordinary trajectories reproduced their entire command sequences, measured states, simulator physics, both cameras and scores. Across the three second-seed intervention branches, every acting input and applied pre-branch control matched; one wrist-only pre-branch frame differed. The compact actor uses the exterior camera.

| Full tasks finished on the same 54 starts | Seed 11 | Seed 22 |
|---|---:|---:|
| Ordinary ACT | 12 | 12 |
| Always enter late, original 55 examples | 7 | 8 |
| Always enter late, 91 examples on four instructions | 5 | 8 |
| Always enter late, 91 examples on six instructions | 7 | 9 |
| Broader motor, frozen signed-turn selector | 11 | 12 |
| Broader motor, frozen direct selector | 10 | 11 |
| Broader motor, fixed schedule per instruction | 11 | 12 |

On the 12 newly taught starts the broader motor finished zero in seed 11 and one in seed 22. The original motor had exactly the same totals there. Neither broader fit finished any of the 18 withheld starts when made to enter late. The ordinary actor finished three. All gate inputs and all three selectors' decisions matched across the two independent ordinary rollouts on every start. The 54 starts are shared across seeds and the interval choices are restricted to the single late opportunity in this study. [Inspect every deployed recovery, selector and reference control](http://127.0.0.1:8852/coverage-comparison/index.html)

### Could the reference controller itself recover those scenes?

After opening the first training seed's results, we reran the reference-assisted controller at both recorded opportunities on all 54 starts. Every pre-branch command, robot state, simulator state and both camera streams matched the student's ordinary prefix. The supplied controller finished 24/54 early and 18/54 late. Ordinary ACT finished 12/54. On the original four instructions the corresponding counts were 15, 15 and 6 out of 24. On the two newly taught instructions both retries finished 0/12 and spoiled all three ordinary successes. More examples of this maneuver therefore cannot be assumed to supply an effective target on those fresh scenes. On the three withheld instructions, early reference retry finished 9/18, with six gains and zero losses against ordinary ACT. Late reference retry finished 3/18, trading two gains for two losses. This is a concrete opportunity to teach a recovery at an earlier moment on unseen instructions. [Watch the source-assisted and learned controllers on identical starts](http://127.0.0.1:8852/coverage-teacher/index.html)

## Should the learned recovery return control to the ordinary actor?

We gave the same learned recovery three futures after late entry. It could keep acting, hand control back to ordinary ACT after 15 steps, or hand it back after 55. ACT received the live scene and observation history at handoff. We measured all three on 60 source starts and sealed both selectors' decisions on a separate 45 before producing either handoff future. Both camera prefixes matched on every target start.

| Execution after late entry | Full goals on 45 fresh starts | Held lifts |
|---|---:|---:|
| Keep the learned recovery active | 9 | 18 |
| Return to ordinary ACT after 15 steps | 4 | 15 |
| Return after 55 steps | 5 | 18 |
| Let the signed geometric selector choose | 9 | 18 |
| Let the direct selector choose | 9 | 18 |
| Ordinary ACT from the start | 12 | 13 |

Neither forced handoff rescued a start where persistent recovery failed. Even selecting the best of the three post-entry alternatives with hindsight yields only nine goals. Persistent recovery and ordinary ACT solved different cases, with six recovery-only wins and nine ordinary-only wins. This panel puts a concrete limit on what changing the exit timing could achieve with the available motor. [Watch the handoffs on all 45 starts](http://127.0.0.1:8852/handoff/index.html)

For an independent online check, we deployed both exit selectors directly on all 18 nominal and large-displacement starts across nine instructions. All 36 actual rollouts reproduced the selected branch's initial state, switch decision, entire applied command sequence and terminal outcome. Each selector finished 5/18.
