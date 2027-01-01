# Does learned geometry improve action timing?

The hypothesis is that a task-conditioned robot can learn an embedding in which a change in direction signals that it is worth choosing a new action chunk. In this LIBERO miniature, each controller buys exactly two planning calls per complete block of twenty controls. The fixed clock spends them at controls zero and ten. The geometric clock spends the second one between controls five and fifteen using the full 96-dimensional mixed trajectory.

## What the robot actually accomplished

Each mature row below covers 40 instructions, two initial layouts and three training seeds. The 240 deployments therefore represent 80 distinct task/layout starts per condition. Success is LIBERO’s terminal task predicate.

| How a chunk produces actions | Fixed clock | Geometric clock |
|---|---:|---:|
| Issue an ordered sequence and execute it | 165/240 | 165/240 |
| Hold an intention and update each action from the latest observation | 74/240 | 64/240 |

Geometry changed which cases succeeded. With queued commands, ten starts improved and ten regressed. Equal weighting per variable-length chunk gave 83/240 solves versus 86/240 for equal weighting per frame, using matched opening schedules. All four main conditions scored zero on the ten excluded long instructions.

## What the mechanism tests established

- **The intention carries causal information.** Replacing the active code with the preceding code at control 15 took the seed-11 controller from 21/80 to 11/80 solves compared with the sham substitution. The median hand displacement over the following five controls was 22 mm among exact matched forks.
- **An imitation shortcut reversed the ranking in deployment.** Repeating the preceding expert command alone yielded arm error 0.02333 on held familiar demonstrations. The mature live decoder reached 0.02638. Removing the previous-command channel before the observer during both training and execution worsened expert imitation but increased autonomous success from 11/48 to 23/48 on the pilot. On a separately registered 32-instruction replication the same frozen models improved from 33/96 to 54/96, a gain of 21.9 points with a 95% instruction-and-seed bootstrap interval of +6.3 to +38.5. Both arms scored zero on excluded long tasks. The intervention also affects the visual encoder’s conditioning. Sensor tests showed increased dependence on measured arm pose.
- **The image comparison detects a real but modest response.** Eleven of twelve separately enrolled mug replays produced a qualifying lift. Moving the mug back while keeping the robot pose and history fixed shifted the mature seed-11 mixed turn by 0.352 on the study’s turn-distance metric. A one-pixel camera shift produced 0.287. Neither changed the commanded gripper sign. These were paired renders of action tapes produced by a separate controller.
- **Terminal success can update the mixer.** On 864 native source trials, 158/432 same-start independent pairs ended with different official rewards. The stochastic intention learner took 67 nonzero updates. Across three fits on reward-excluded starts it achieved 58/132 versus 54/132 for resource-matched continued imitation. The frozen starting controller solved 21/44 unique starts, equivalent to 63/132 if repeated across fits. Neither adapted arm completed a goal after a confirmed drop and same-target reacquisition.
- **Learning timing and intentions jointly did not establish a transfer advantage.** On another 44 starts across three fits, the signed geometry policy solved 60/132, the matched direct state gate 61/132, and the same signed-trained issuer with a fixed clock 65/132. Only policy decisions that were sampled received a timing gradient. There was one confirmed drop, reacquisition and eventual solve in each live-gate arm.
- **Isolating timing on the stronger queued motor gave a similar result.** Six timing fits used 1,728 fresh nominal source attempts while every command-policy parameter stayed frozen. Signed geometry solved 56/132, the direct gate 59/132, the source-calendar control 54/132 and fixed timing 21/44 unique starts. The signed-minus-direct difference was −2.3 points [−9.1,+3.0]. Independent replay matched all 139,925 held commands exactly. The first 60 engineering diagnostic runs were excluded after a gradient check identified a frozen timing-mixer copy.
- **Flexible allocation changed the robot’s schedule.** With six openings anywhere in 60 controls and gaps of 1–20, the signed geometry model changed 58–69% of its initial schedules under identical random draws. Geometry solved 37/88, direct state 38/88, a calendar sampled from source 38/88 and fixed timing 20/44 unique starts. There were four paired wins and five losses against direct state, −1.1 points [−11.4,+11.4]. Across both seeds, the robot used exactly six openings in every complete block. Uneven timing alone is weak evidence of learned importance: the neutral law already spends unevenly in 75.6% of blocks. A separate camera-only diagnostic had used one of the held layouts. Its data did not train or select these clocks.

## Research decision

The study establishes that terminal outcomes can train a full-dimensional timing mixer and alter real opening decisions. It also shows that previously issued information still influences the arm and final goal. The advantage of signed geometry over a conventional timing gate remains unproven under both local cut placement and wider allocation.

The next high-value question is whether there is enough obtainable return from timing alone in these nominal scenes. Start from saved simulator states shortly before two *legal* calendars diverge, execute both with the command motor frozen, and measure how often the physical task outcome can change. Keep fork selection independent of geometry. A sizable effect would motivate studying which observations predict the better calendar. A small effect would put a practical ceiling on this miniature benchmark's ability to distinguish timing methods.

## Scope and reproduction

The starting model was a compact pretrained dual-camera controller with 56-pixel inputs. These tests trained temporal and motor components using 1,183 demonstration episodes from 30 instructions. The source imitation evaluation held out 131 episodes. An additional 379 expert episodes from all ten long instructions were scored after fitting. Robot outcomes came from independent closed-loop deployments. This design establishes effect sizes for the miniature and does not estimate performance against a fully trained π0.5 or a LIBERO leaderboard entry.

The canonical local study directory is `/media/raghav/HardDrive1/ActionTokenisation/intention_study`. Open its `index.html` directly for the full paired outcomes, camera films, action and embedding traces, plots, and Rerun selections. The main native archive independently verified 3,808 trial files and replayed 992,987 actions. Every gripper sign matched, with maximum continuous discrepancy under one millionth. The project’s `sim/intention_study` directory contains the registrations, runners, audits, reporting and recording exporters.
