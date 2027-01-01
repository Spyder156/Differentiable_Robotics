# Can a robot revise a chunk when a new camera frame arrives?

The robot proposes ten commands. After executing four, it can keep the remaining six or revise them. The original second pass reuses the scene from the beginning of the chunk. We built a reader that can see what happened after those first four commands. Both camera conditions receive the goal, current robot state, four preceding commands, and the same proposed future.

## Does the reader use the new images?

We trained separate fresh-camera and older-camera readers on the same 864 demonstration windows and calibrated them on another 132. We evaluated three training seeds on 660 windows from 165 demonstrations of 12 instructions excluded from these fits. Each window contributed six arm and gripper commands. The foundation motor already had LIBERO exposure.

| Source of the six commands | Mean absolute arm error ↓ | Gripper sign error ↓ |
|---|---:|---:|
| Keep the original six | 0.017345 | 0.773% |
| Revise with older images | 0.017455 | 0.797% |
| Revise with fresh images | 0.017512 | 0.797% |
| Give the trained fresh reader older images at evaluation | 0.017512 | 0.797% |

The last row isolates the visual input with identical weights and robot feedback. Replacing the fresh images changed arm error by less than 0.000001 on average. The 95% task-bootstrap interval for fresh minus delayed spans −0.0000036 to +0.0000027. Fresh images gave the system an opportunity to react. These imitation results give little evidence that the trained reader used that opportunity.

Only 67 of 3,960 target commands switched gripper sign relative to the preceding command. The deployed seed changed zero gripper signs relative to carrying the proposal. Aggregate gripper accuracy can therefore look strong while saying little about grasp recovery. All percentages above give each instruction equal weight.

## Does INERTIA preserve enough kinds of turns?

We fitted 12 matched action heads, crossing DINO or INERTIA with current or historical camera input across three seeds. Both encoders with history saw exactly the same frames. We measured how variation in the resulting 96-coordinate turns was distributed across directions, using all 660 held windows.

| With camera history | Arm error ↓ | Turn variation in first three principal directions | Directions needed for 90% |
|---|---:|---:|---:|
| DINO | 0.017704 | 28–31% | 53–54 of 96 |
| INERTIA | 0.017713 | 65–68% | 10–13 of 96 |

INERTIA concentrates the turns considerably more. Subtracting the mean turn of each instruction leaves nearly identical percentages, so differences between instruction averages do little to explain the concentration. The head still uses directions beyond the first three. These measurements describe the enriched **turns** on this panel, and do not measure how much information survives in the entire image embedding.

The paired 95% task interval for the INERTIA–DINO arm-error difference spans −0.000018 to +0.000033. All four head designs made the same 0.75% gripper sign error on the ten-command prediction. The six-command revision test above uses a different decision point and horizon.

## Did the encoder pilot replicate in whole-task rollouts?

We kept the released π0.5 motor and its eight-control execution cadence fixed. Every alternative got the same initial robot state and camera views. This tests the encoder and the action correction it produces. The learned geometric chunk boundary is a separate component.

| Encoder confirmation | Stock π0.5 | Frozen INERTIA | Action-trained INERTIA |
|---|---:|---:|---:|
| Source-selected correction strengths, all 160 starts | 157 | 157 | 154 |
| Same correction strength 0.25, all 160 starts | 157 | 157 | 156 |
| Same correction strength 0.50, all 160 starts | 157 | 151 | 154 |
| Source-selected strengths, 88 starts with instructions held from the new heads | 86 | 86 | 84 |

The action-trained encoder rescued two starts and lost five versus stock at its source-selected strength. Its change in whole-task success was −1.88 percentage points, with a 95% instruction-bootstrap interval of −5.00 to +1.25. Matched-strength comparisons changed sign with strength. The 24-start pilot's two extra successes did not replicate across the larger panel.

In a separate matched camera comparison over 80 of those starts, DINO with history solved 78, INERTIA with history solved 79, and stock solved 79. INERTIA with history rescued two and lost one versus DINO with history. Against stock it rescued one and lost one. Current-image-only DINO solved 79 and current-image-only INERTIA solved 78. These 80 starts overlap the 160 and cannot be added as independent evidence.

On 40 further starts, stock solved 38. Action-trained INERTIA solved 38 for each of two independent training seeds. Frozen INERTIA solved 39 and 38. The complete paired scores, controls, and replay reader are under `attention_confirmation/` on the project HDD.

## Did fresh images improve recovery in LIBERO?

Each of 22 held instructions contributed three starts with a negative horizontal pulse, a neutral control, or a positive pulse. Five alternatives ran from each start on the same machine. The policy reached the decision on 63 of 66 starts. On 60 starts, all alternatives reached it with exactly matching camera, robot and action histories. The first column includes every registered start.

| Action at the decision | Goals / 66 enrolled | Goals / 60 exact, reached |
|---|---:|---:|
| Keep the current plan | 64 | 58 |
| Run a second pass on the cached scene | 64 | 58 |
| Ask π0.5 for a fresh plan | 63 | 57 |
| Revise using older images | 64 | 58 |
| Revise using fresh images | 60 | 54 |

The fresh reader lost four starts that its separately trained older-camera control solved and rescued zero. All four losses occurred under signed pulses. The task-bootstrap interval for its difference versus the older-camera control was −13.6 to 0 percentage points. With the fresh reader’s weights held fixed, substituting its launch images changed executed arm commands by a mean absolute 0.000084 and changed zero gripper decisions across the 60 exact cases. The four losses cannot be attributed to the image swap alone.

Training selectors on both ordinary and perturbed source examples gave an apparent gain on the historical strict panel. At 30 fresh-plan offers, direct-state selection improved from 57 to 60 goals out of 60, and turn-based selection improved from 57 to 59. On the repeat panel both went from 59 to 57. Continuous physical prefixes differed across machines even with the same enrolled instructions, layouts and seeds. Each reported policy contrast uses alternatives run on the same machine.

The complete recovery experiment produced 1,152 source, 288 validation and 330 held trajectories, with all 1,770 matched to producer digests. Trace tables and camera replays are under `attention_arrival/native/presentation/index.html`. The independently locked selector comparisons and their visualizations are under `attention_arrival/selector_coverage/index.html`.

## Where this sits in the project

- **Encoder.** On 24 simulated starts, stock π0.5 completed 22, the frozen INERTIA variant completed 23, and the action-trained INERTIA variant completed 24. Both gains over stock came from different layouts of the same two-pot instruction. This motivated the all-instruction confirmation.
- **Boundary selection.** On a separate 44-start panel, the full-vector geometric selector completed 43 tasks when allocating a cached second pass. The direct gate and the schedule completed 40 each. Simply keeping a ten-command plan also completed 43. With a fresh π0.5 query, the schedule completed 44, geometry 43, and the direct gate 42.
- **Recovery.** An informative turn, a useful alternative action, and a correct choice between them are three different claims. A paired simulator fork tests the alternative action by replaying the same start and intervention under each choice and grading the final task outcome. Expert-command error alone cannot establish recovery.

The numerical outputs are in the project HDD under `attention_arrival/held_demo/results.json`, `attention_inertia/native_scores.json`, and `attention_motor/native/NATIVE_RESULTS.md`. Synchronized replays of both encoder rescues are in `attention_inertia/replay/`.
