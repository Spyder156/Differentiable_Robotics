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

## Where this sits in the project

- **Encoder.** On 24 simulated starts, stock π0.5 completed 22, the frozen INERTIA variant completed 23, and the action-trained INERTIA variant completed 24. Both gains over stock came from different layouts of the same two-pot instruction. This motivated the all-instruction confirmation.
- **Boundary selection.** On a separate 44-start panel, the full-vector geometric selector completed 43 tasks when allocating a cached second pass. The direct gate and the schedule completed 40 each. Simply keeping a ten-command plan also completed 43. With a fresh π0.5 query, the schedule completed 44, geometry 43, and the direct gate 42.
- **Recovery.** An informative turn, a useful alternative action, and a correct choice between them are three different claims. A paired simulator fork tests the alternative action by replaying the same start and intervention under each choice and grading the final task outcome. Expert-command error alone cannot establish recovery.

The numerical outputs are in the project HDD under `attention_arrival/held_demo/results.json`, `attention_inertia/native_scores.json`, and `attention_motor/native/NATIVE_RESULTS.md`. Synchronized replays of both encoder rescues are in `attention_inertia/replay/`.
