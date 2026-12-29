# Do motion-based action boundaries help when the policy learns to use them?

[Open the synchronized local rollouts](http://127.0.0.1:8853/)

The miniature experiment starts the robot policy from random weights. The pretrained experiment updates the native velocity projection of a released π0.5-LIBERO action expert. In both experiments the action readout and temporal mixer train together. During evaluation we compare the official terminal task outcome on exactly matched scenes. A grasp or a small action error measures something different.

| Full task completions | Fixed timing | Direct gate | Geometric turn |
|---|---:|---:|---:|
| Miniature, 1,800 training updates | 11/40 | 10/40 | 13/40 |
| Miniature, 18,000 training updates | 30/40 | 30/40 | 30/40 |
| Same 1,800-update motor, timing trained on native outcomes | 11/40 | 8/40 | 13/40 |
| Mature miniature, target moved 3 cm mid-plan | 7/12 | 9/12 | 6/12 |
| Released π0.5 with matched fine-tuning | 40/40 | 37/40 | 39/40 |

The unchanged π0.5 checkpoint solved 40/40 on its main panel. The two 13/40 geometric scores come from distinct learned policies and objectives. The practical question is whether adapting the clock to what the robot sees beats an equally early or late fixed schedule on fresh tasks.

## Miniature robot policy

Each frozen, ordered INERTIA camera encoder emits seventeen regional and global cell vectors per frame. The two cameras share the encoder and have separate calibrated projections. The trainable causal mixer receives the two camera groups, robot feedback, previous applied actions and instruction. The chunk head predicts 20 ordered commands. The geometric head uses the difference of two normalized 96-dimensional directions, scored against a learned orientation conditioned on the held plan and earlier states. A corresponding direct head scores the current enriched state. The fixed arm calls once at step 0 and again at 10. The other arms can move the second call between steps 5 and 15. Every complete 20-control block has exactly two paid action-plan generations.

All three methods used the same sequence of sampled demonstrations and starting parameters within a seed. Training used 1,183 familiar demonstration episodes and reserved 131 for validation. Thirty short-suite LIBERO instructions were represented in training; the ten long-suite instructions were withheld. A native benchmark panel uses one official initial state per instruction. The long-suite result mixes instruction novelty and task length. The native nominal benchmark does not isolate either factor alone.

The demonstration-trained adaptive loss considers the error on the actual ordered controls that would be used before and after each eligible new plan, under causal stopping probabilities. This supplies boundary gradients to the camera projections and mixer. A separate experiment uses real paired outcomes for the credit signal. Demonstration files are time-stamped at 10 Hz and the native harness advances at 20 control ticks per simulated second. This implementation measures time in ticks and does not resample the source trajectories.

All 18 training runs (three seeds, three methods, two update budgets) completed. On held-out demonstrations with 18,000 updates, both adaptive clocks reduced ordered action error against borrowing the boundary times of another demonstration of the same task and phase. More motor training did not improve alignment of the geometric cuts to jaw switches; geometric cuts aligned in 29.7% of the measured blocks, direct in 32.1% and fixed in 33.6%.

The initial 1,800-update models solved 11/40 for fixed, 10/40 for direct and 13/40 for geometric timing. Against fixed timing, geometry gained three starts and lost one; against direct timing, it gained five and lost two. All completions came on the 30 familiar tasks. The paired 95% bootstrap interval over the 40 instructions was −5 to +15 percentage points for geometry versus fixed and −5 to +20 for geometry versus direct. Three-seed demonstration-fit comparisons and the held-out camera ablations are available in the source study. The closed-loop results in this paragraph are training seed 11.

Holding the imitation-trained geometric motor itself fixed, it solved 13/40 with its own timing and 10/40 when forced to replan at tick 10. Five starts improved and two worsened. This isolates a difference made by scheduling even with the same decoder weights.

### What changed after ten times the training?

With 18,000 updates, the fixed, direct and geometric policies each completed exactly the same 30/40 starts. Every familiar task succeeded, and every withheld long-suite task failed. The initial +2 and +3 geometric margins therefore did not persist on this nominal single-layout panel. All three identical endpoint sets leave no outcome-level evidence favoring a timing mechanism here. A second layout or a physical disturbance can create a different opportunity for an intervention.

### Does geometry help when a target moves unexpectedly?

We physically shifted the target 30 mm left or right three ticks into an existing plan. Each policy had the same physical trajectory as its own nominal run until the shift. There were six movable-object tasks with two directions each. All three mature treatments had succeeded on the six nominal scenes. Under displacement, direct timing solved 9/12, fixed solved 7/12 and geometric solved 6/12. Direct succeeded on all six scenes where geometry succeeded and on three additional scenes. Geometry changed the time of its next replan relative to its own nominal behavior in just 3/12 cases. This is evidence against the claim that the current geometric clock reliably detects changes that call for replanning. The panel has only six distinct instructions.

## Released π0.5 action expert

We verified the 16 released model files and used OpenPI's LIBERO inputs and native flow sampler. The starting stock policy reproduced the official sampler exactly on the first live input and matched noise. A geometric model, direct model and fixed-timing model each trained 684,194 parameters from matched initialization and batches for 500 updates. Each received 120 demonstration blocks from 30 short-suite instructions with 28 separate validation episodes. The released model already has LIBERO-specific training, so these results do not constitute an unseen-instruction benchmark for π0.5.

The three-frame causal mixer reads the original camera tower summaries separately for each view, the prompt/state representation and robot feedback. Its learned rank-16 update and context bias are merged into the original final velocity projection before each native plan. The rest of the pretrained network stays frozen. During fitting, all ten forecast actions and the expected executed portions contribute to the normalized flow loss. One sampled flow time and temporally coupled noise field are cached per demonstration block. Evaluation calls the complete ten-step native denoiser. This is a parameter-efficient fine-tune; a full action-expert or full-network fine-tune is a separate experiment.

Each complete 16-step block has two calls. Stock and the fixed fine-tune call at 0 and 8. Direct and geometric can use 6, 8 or 10 for the second call. All four use the same official initial state, cameras, simulator horizon and tick-indexed noise. The pretrained geometric clock measures the full-dimensional change in normalized direction with a learned coordinate scale. Its readout differs from the miniature policy's plan-conditioned signed turn.

| Native task completions | Stock at 8 | Fine-tuned fixed | Fine-tuned direct | Fine-tuned geometric |
|---|---:|---:|---:|---:|
| All 40 instructions | 40 | 40 | 37 | 39 |
| Thirty short-suite instructions | 30 | 30 | 28 | 30 |
| Ten long-suite instructions | 10 | 10 | 9 | 9 |

The stock policy solved all 40 nominal starts. On 28 held-out demonstration probes its full velocity mean squared error on the seven physical action coordinates was 0.00675, compared with 0.01048 fixed, 0.01056 direct and 0.01041 geometric after fine-tuning. The small fine-tune made that prediction metric worse even where the task still succeeded. The miniature wrist control was encouraging on familiar tasks, but adding a wrist path to a small pretrained adapter is not automatically beneficial. Replacing only the adapter’s wrist features with their training mean lowered held-out executed velocity error for all three fine-tunes; the original expert continued to receive the real wrist camera.

### Is a pretrained motor incompatible with geometric timing?

The two-mug instruction asks the robot to place the white mug on the left plate and the yellow-and-white mug on the right plate. Both action experts solved the identical scene at fixed timing. The stock expert finished in 279 ticks and the turn-trained expert in 237. Both ran out of time at tick 520 under geometric timing. The first timing difference was tick 6. The nominal and crossover processes had identical initial state and images but a maximum difference of 0.002 in the first planned actions for the same motor. We repeated the four treatments together in one process. For each motor, the applied commands, physics, both camera hashes and measured state were identical until the clocks disagreed at tick 6. The turn-trained motor again succeeded with fixed timing (237 ticks) and failed with the geometric clock (520 ticks). The stock motor timed out with both clocks on this repeat. Its original fixed-clock solution therefore did not reproduce across processes. The controlled evidence attributes a failure to timing for the turn-trained motor on this scene. Across the broader panel, each policy only had one run per layout. The remaining question is which visible changes deserve an early new plan. We cannot infer the purpose of each individual boundary from the terminal outcome.

Across the 40 nominal starts geometric timing chose tick 6 on 310 of 411 second calls, tick 8 on 60 and tick 10 on 41. The direct gate chose the three ages 134, 42 and 243 times. This motivates the control that reuses a source-trained constant time with the same expert. The quota applies to each complete block. Policies that take longer to finish can generate more total plans per task.

[Download the synchronized four-way Rerun recording](http://127.0.0.1:8853/rollouts/matched.rrd)

Across all 40 starts in the clock-swap panel, the **unchanged** released action expert solved 38/40 under the geometric clock and 39/40 under the direct clock. Comparing those two clocks within the same process, all 40 pairs had identical physical prefixes until the first different query. One scene favored geometry and two favored direct. With the two fine-tuned motors both forced to replan at tick 8, each solved 39/40. These comparisons distinguish an adaptive clock coupled to its own motor from the ability to transfer that clock onto the stock motor.

On the balanced eight-scene control panel, a constant source-trained time and an instruction-specific time both solved 8/8 using the geometric motor. The adaptive geometric clock solved 7/8 on those same nominal scenes. With sliding friction reduced to one quarter, stock, direct and geometric solved 8/8 and fine-tuned fixed solved 7/8. Some previously hard scenes became solvable after this change in contact physics, so this small panel cannot rank general recovery ability.

## When does task completion supply a boundary gradient?

A frozen miniature fixed-timing actor supplied two authentic closed-loop futures on 90 separate source starts. Only the time of one plan call differed. Both branches received the same physics, observations and controls before that choice. On 60 fitting starts, calling earlier gained one completion and lost three. On 30 independent source-validation starts, it gained one and lost zero. In total the two choices solved 45 and 46 starts; the best measured choice per start solved 48. Three episodes terminated before the contemplated fork. The deployed readouts were selected at 30 geometric updates and 10 direct updates on the validation surrogate. They share the original actor. Those changes establish real learning from task consequences; their value is judged on new deployments.

The miniature simulator and its project-trained vision weights ran on the original prepared pod. An automatic approval review rejected copying a private camera-input bundle to the extra training worker. A separate partial camera staging copy on the pretrained worker was removed, and the public π runs used the released vision tower. Raw records and heavyweight checkpoints are hosted on the project HDD.


## What the comparison establishes

- **Can an action generator learn to use different plan lengths?** Yes. Both trained adaptive generators executed complete ordered plans and matched the fixed generator on every familiar start after longer training. Held-out demonstration error was sensitive to using the boundary from the right visual history.
- **Does INERTIA help relative to DINO?** This comparison holds the visual encoder fixed across the miniature arms. The pretrained study uses π0.5’s own camera representations. Neither estimates the relative contribution of INERTIA versus DINO.
- **Why preserve a pretrained motor in one test?** The shared-motor comparison isolates when to spend a plan call. Joint matched training gives each timing rule an opportunity to shape the motor that will execute its plans. Both tests are needed because a boundary and its action sequence can compensate for one another.
- **What would justify scaling?** On fresh layouts, with tasks, cameras, demonstrations and planning budget matched, the geometric clock should gain more completions than it loses against both the direct gate and simple clocks with the same timing distribution. Contact disturbances create a measurable opportunity here. Replication across training seeds and layouts should precede a claim of transfer.

## What happens if only the clock learns from real task outcomes?

We deployed the exact same 1,800-update action generator with three clocks on all 40 fresh layout-12 starts. Geometry solved 13/40, direct solved 8/40, and fixed solved 11/40. For every pair the physics, exterior and wrist images, measured robot state and commands matched up to the first different replan. Geometry gained six starts and lost one against direct (+12.5 percentage points; paired task-bootstrap 95% interval 0 to +25). It gained five and lost three against fixed (+5 points; interval −7.6 to +20). No method solved any of the ten withheld long tasks. No human boundary annotations were used.

We also tested a single timing decision in isolation on a different layout with sealed predictions for 24 independent instructions. Twenty-three reached the decision. The two futures had a different final outcome just once. Geometry selected the successful alternative for 5/24 total completions, direct for 4/24. Both untrained clocks already selected the better alternative on that lone informative start. This sparse single-decision test gives no evidence that return training taught a transferable representation.

The median second-plan times were 6 ticks for geometry, 15 for direct and 10 for fixed. This leaves open whether a scene-dependent change in direction is useful beyond a preference for an earlier or later plan. Across the 30 familiar starts solved by every mature policy, the average times to goal were 5.80 seconds for fixed, 5.70 for direct and 5.83 for geometric timing.

### Did the geometric clock beat simply replanning earlier?

On the eight balanced miniature starts, the identical motor solved **4/8 with a constant second call at tick 6**, **3/8 with outcome-trained geometry**, **2/8 with the outcome-trained direct gate** and **1/8 at fixed tick 10**. Every geometric success was also a constant-six success. The extra success was the bowl placement. Tick 6 was selected after seeing the geometric clock’s median in the larger target cohort, so this is an exploratory check on eight previously evaluated starts. It is sufficient to keep the claim narrow: timing affects task success, and the current results leave a simple earlier cadence as a viable explanation.

## Secondary comparisons at the time limit

A stronger shared miniature motor solved 18/27 with fixed timing, 20/27 with the direct gate and 20/27 with the geometric clock on the completed three-way matches. One same-start pair had a wrist-image mismatch before the clocks diverged. On the separate imitation-trained direct motor, adaptive and forced-at-10 timing each solved 8/31 completed matched starts. These two auxiliary panels ended before all 40 starts. The main 40-start comparisons above were completed. [Download the per-task outcomes](OUTCOMES.json).
