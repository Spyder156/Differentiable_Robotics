# Verification of encoder_v1b step 6000 on held-out LIBERO-10 (379 demos)

| | frozen DINOv2-B [cls;grid] (13056-d) | Inertia v1a (2304-d) |
|---|---|---|
| components for 90% of variance | 66 | 8 |
| components for 99% of variance | 201 | 20 |
| participation ratio (effective dims) | 8.31 | 4.3 |
| variance in top 3 components | 0.45 | 0.677 |
| linear readout: end-effector xyz (R²) | 0.978 | 0.945 |
| end-effector rotation (R²) | 0.889 | 0.788 |
| finger opening (R²) | -0.688 | -0.354 |
| episode progress (R²) | -0.885 | -0.724 |
| gripper command (accuracy) | 0.882 | 0.789 |
| task identity, 10-way (accuracy) | 0.976 | 0.989 |
| frozen DINO CLS recovered from the vector (R²) | 1.000 | 0.659 |
| retrace: same-pose pair distance ÷ random-pair distance (median) | 0.44 | 0.13 |
| same, 10th percentile | 0.32 | 0.07 |
| same-pose pair distance ÷ median adjacent-frame step | 1.80 | 3.40 |

Retrace pairs: 519. 1.0 on the random-pair ratio means a same-arm-pose pair is as far apart as two random frames; 0 means the vector only encodes arm pose.

## Ten-encoder-table protocol (task 0, 10 demos, 240 shift frames)

| encoder | 1px shift / next | 2px shift / next | bend g1 | pause floor |
|---|---|---|---|---|
| frozen DINOv2 B/14 @224 (CLS) | 1.00 | 1.35 | 104° | 0.48 |
| Inertia v1a (2304-d) | 1.05 | 1.91 | 37° | 0.19 |
