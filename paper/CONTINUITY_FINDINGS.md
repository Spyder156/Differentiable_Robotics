# Visual continuity and action boundaries in LIBERO

## The decision

Preserve action-relevant spatial changes in the encoder. Keep the case for geometric timing separate. An annotated visual reference can rescue a grasp during closed-loop execution. The original geometric clock nearly always waited when transferred to full episodes.

## Transfer on a released motor

Every row uses the same released π0.5 LIBERO motor. The first four controllers have two plan calls per complete twelve controls. The last two choose their own call budgets. Counts measure complete official task success.

| Controller | LIBERO-10, ten tasks | Four shorter tasks with 6.5 cm shift | Ten selected LIBERO-90 tasks |
|---|---:|---:|---:|
| Fixed every six controls | 28/30 | 6/8 | 7/20 |
| GeoAAC, equal budget | 28/30 | 7/8 | 7/20 |
| Adaptive geometric timing | 28/30 | 7/8 | 8/20 |
| Direct learned timing | 29/30 | 6/8 | 12/20 |
| π0.5 executing its full ten-control plan | 26/30 | — | 11/20 |
| GeoAAC, unrestricted cadence | 28/30 | — | 7/20 |

All methods share physical starts, camera observations at reset, and first motor plans. The LIBERO-90 panel includes every screened task with one success in two independent historical starts. Its new scores estimate success on those selected tasks.

On long tasks the historical adaptive geometric clock made zero early decisions out of 645. On short shifted tasks it made zero out of 125. Uniform and adaptive geometry executed bit-identical commands on all 38 starts. On the harder panel, the direct head's four extra solves came from one bowl-to-drawer task, one drawer closure, one can-to-tray task, and one two-bowl stack. Geometry had zero exclusive wins against that head. The explicit goal-conditioned signed turn also chose early just once in 511 opportunities.

## Relearning where to turn

The geometric head scored above its threshold on 40/80 fitted source action forks, 1/16 validation forks, and 3/48 earlier withheld forks. We therefore captured fresh source histories at ordinary points throughout complete episodes. Both alternatives ran to termination from each verified state. Of 32 training and 16 validation pairs, none flipped terminal success. Ordered motor paths and differences in completion time still supplied training targets. The six timing controllers below then faced entirely fresh initial states.

| Timing controller | LIBERO-10 | Selected LIBERO-90 | Early choices / all choices |
|---|---:|---:|---:|
| Fixed six | 10/10 | 3/10 | — |
| Blind fair coin | 9/10 | 2/10 | 283/525 |
| Historical geometry | 9/10 | 4/10 | 0/506 |
| Historical mixer, threshold from ordinary source episodes | 9/10 | 4/10 | 141/501 |
| Geometry fitted with ordinary futures | 9/10 | 4/10 | 21/505 |
| Direct gate fitted with ordinary futures | 10/10 | 5/10 | 325/452 |

Recalibrating the historical clock on ordinary source observations changed its early choices from 0/506 to 141/501, while total solves stayed 13/20. Two starts were gained and two lost. Retraining the geometric mixer yielded 21/505 early choices and the same thirteen solved starts as the historical geometric model. The matched retrained direct gate solved 15/20. Across the 48 new physical pairs, 33 changed duration.

The blind clock chooses at random between the same two opportunities. Source recalibration keeps the entire historical network fixed. The last two heads train on the same historical and new physical branch returns, with the same three seeds. One fresh start per instruction makes this a mechanism test.

## The camera and the motor

- **Spatial precision saved real placements in simulation.** Move the target by 5.5 cm. A single annotated successful reference plus live image registration placed 14/18 objects. The otherwise identical zero-shift controller placed 3/18. On the eight displaced held-out long layouts, placements improved from 3 to 6 and full goals stayed 2. Both mugs reached their microwaves, and both associated closure predicates stayed false. This controller uses a reference from the same instruction and a hand-designed matcher. This intervention isolates the effect of visual target registration.
- **Forced smoothness removed information.** Same-time optical consistency reduced one-pixel sensitivity by 72% and real adjacent-frame motion by 75%. Physical branch supervision improved eight-control hand-displacement decoding from 7.76 to 6.89 mm against matched optical training on 40 independent native starts. A command-average control reached 6.90 mm. On unseen demonstrations, gripper-switch F1 improved and continuous arm error worsened.
- **The first motor difference was in the arm on all 36 paired starts.** Returning current features at first fingertip contact and twenty controls later gave the same terminal outcomes. Six from-scratch fits then tested separate bandwidths explicitly. The split arm/gripper policy solved 60/72, the homogeneous smoothed policy 62/72, and the homogeneous current-image policy 64/72. On 64 applicable attempts, true held lifts were 47, 50, and 51.
- **A successful grasp can still lead to failure.** Giving the weak motor a privileged object-relative wrist and gripper sequence lifted 5/6 previously held-out targets versus 0/6 under the parent. All five objects were still held when control returned to the parent. All five were subsequently lost, and no complete placement followed.

## Next research milestone

Train a causal visual state that preserves the relation between hand, manipulated object and destination across approach, lift, transport and release. Keep the unsmoothed visual residual available to the mixer. Supervise full ordered actions and resulting changes in state. Use simulator poses for auxiliary training targets or diagnosis, then evaluate from cameras, language and robot measurements alone. Choose training scenes where alternate replan decisions can genuinely change the outcome. The scaling criterion is a repeatable gain in complete held-out tasks over both direct and fixed timing at matched motor and call budget.

[Open the synchronized camera and action reader on the research workstation](http://127.0.0.1:8850/)
