# Does this observation justify extra computation?

At a decision point the robot already has a ten-action proposal from the released π0.5 motor. It can keep executing that proposal, refine the same proposal with a second attention pass, or query π0.5 again from its current cameras. Each alternative is executed from the same simulator state and evaluated against the instruction's official completion predicate. These choices have different inference costs.

## What the geometry measures

The first pass produces three 96-coordinate visual vectors from chronological exterior and wrist images. The turn is the difference between the two successive unit tangents. Its 96 signed coordinates describe the direction of bending in the encoder's coordinate system. Reversing the entire three-point path leaves that vector unchanged. Robot state, the active ordered action plan and decision time are supplied separately.

The primary readouts compare the turn, the latest visual vector, their full chronological history, a robot-and-plan control and a clock-only control. Each uses the same source-native terminal differences and kernel family. A separate readout uses the turn along the ordered future plan. The held-out instructions were excluded from these selector and refiner fits. The released π0.5 motor itself has LIBERO training exposure.

## What a stationary image revealed

On 132 distinct observation windows from the source-validation demonstrations, the median turn length was 1.58 with real changing images. Repeating the identical last stereo pair in all three slots produced a median of 1.75. The median cosine between these two full-vector turns was 0.80. An identical chronological pair of images also gave differently oriented tangents when its relative position and earlier context changed.

We therefore evaluated a second temporal representation. Each point is the latest vector from a trailing three-frame window. The three windows end at distinct physical times and place their latest vectors at the same learned attention position. With repeated images, this gave zero turn in every validation case. With changing images, the median turn was 1.27. All three points and every readout retain the full 96 visual coordinates.

The interactive `selector/time_geometry.html` displays all 132 source windows, their actual exterior/wrist photographs and their paths on a common projection fitted to source training data. `selector/slot-geometry.pdf` shows the full-dimensional measurements used in the analysis.

## How to interpret the tests

- **Single decision.** Each reached test case has three measured physical futures. Rankings at a fixed intervention count compare placement at identical cost. They use scores across independent cases. Source-derived thresholds and a sequential reservation rule can decide as observations arrive.
- **Repeated decisions.** In a separate whole-episode deployment, each complete 40-control block offers four opportunities and spends one extra pass or one extra foundation query. Every method pays for all four inspections. Early termination can change actual episode cost.
- **Within-instruction control.** Exchange the sealed decisions of two layouts in the same instruction and time band. Each pair retains exactly the same intervention count, permitting a test of scene-dependent placement.
- **Imitation credit.** The motor's original expert histories provide 864 training and 132 validation windows. We verified the original historical frames, measured robot vectors and all ten demonstrated actions byte-for-byte against the public parquet. Four controls later, the second pass reduced mean remaining-plan error from 0.01949 to 0.01938 on validation, with 76 windows improving and 56 worsening. These are demonstration errors. The return-trained heads learn from true simulator goal differences independently.
- **Learned geometry.** A separate four-arm comparison crosses direct state versus full-vector turn with a trainable versus frozen temporal mixer. Its three fitting seeds share the same native source/validation payoff pairs and the same immutable action generator.

The machine-readable protocols, source weights, blind choice receipts, paired physical returns and reader are under the project HDD at `attention_motor/selector`. The independently fitted end-to-end mixer is under `attention_motor/attention_credit`. The prefix parity audit distinguishes reached exact comparisons, early termination and measured simulator differences.
