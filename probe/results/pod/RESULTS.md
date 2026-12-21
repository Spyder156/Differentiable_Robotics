# Stage 0a probe: turning of frozen DINOv2-B latents on 100 LIBERO episodes (2026-12-19)

Episodes 100, gripper events 250, window ±5 frames, null = 200 circular shifts per episode, σ = 0.05.

| feature set / metric | dims | θ near events / elsewhere | mean z | episodes z>2 | turning concentration | median boundary dist ours / uniform | events within 5 frames ours / uniform | lag-1 autocorr of θ |
|---|---|---|---|---|---|---|---|---|
| CLS main | identity | 768 | 1.01 (103°/102°) | +0.43 | 0.06 | 1.01 | 16 / 16 | 0.22 / 0.21 | 0.05 |
| CLS main | PCA-32 | 768 | 1.02 (103°/101°) | +0.42 | 0.06 | 1.01 | 16 / 16 | 0.21 / 0.21 | -0.02 |
| CLS main | PCA-8 | 768 | 1.01 (102°/101°) | +0.26 | 0.03 | 1.01 | 16 / 16 | 0.21 / 0.21 | -0.05 |
| patches main | identity | 12288 | 1.02 (102°/100°) | +0.97 | 0.20 | 1.02 | 16 / 16 | 0.22 / 0.21 | 0.14 |
| patches main | PCA-32 | 12288 | 1.03 (102°/99°) | +0.79 | 0.12 | 1.03 | 16 / 16 | 0.22 / 0.21 | 0.02 |
| patches main | PCA-8 | 12288 | 1.02 (102°/100°) | +0.33 | 0.06 | 1.01 | 16 / 16 | 0.21 / 0.21 | -0.05 |
| CLS+patches main | identity | 13056 | 1.02 (103°/101°) | +0.69 | 0.11 | 1.01 | 16 / 16 | 0.22 / 0.21 | 0.10 |
| CLS+patches main | PCA-32 | 13056 | 1.02 (103°/101°) | +0.48 | 0.05 | 1.01 | 16 / 16 | 0.21 / 0.21 | -0.01 |
| CLS+patches main | PCA-8 | 13056 | 1.01 (102°/101°) | +0.25 | 0.00 | 1.01 | 16 / 16 | 0.21 / 0.21 | -0.05 |
| CLS+patches wrist | identity | 13056 | 0.99 (105°/105°) | -0.20 | 0.01 | 0.99 | 16 / 16 | 0.21 / 0.21 | 0.04 |
| CLS+patches wrist | PCA-32 | 13056 | 0.99 (104°/105°) | -0.16 | 0.00 | 0.99 | 16 / 16 | 0.20 / 0.21 | -0.01 |
| CLS+patches wrist | PCA-8 | 13056 | 0.99 (104°/105°) | -0.14 | 0.00 | 0.99 | 16 / 16 | 0.21 / 0.21 | -0.03 |
| proprio | identity | 8 | 1.86 (14°/8°) | +1.61 | 0.40 | 1.62 | 11 / 16 | 0.32 / 0.21 | 0.61 |
| all (block-scaled) | identity | 26120 | 1.03 (91°/89°) | +0.21 | 0.01 | 1.02 | 15 / 16 | 0.21 / 0.21 | 0.68 |
| all (block-scaled) | PCA-32 | 26120 | 1.04 (67°/64°) | +0.15 | 0.05 | 1.02 | 15 / 16 | 0.22 / 0.21 | 0.68 |
| all (block-scaled) | PCA-8 | 26120 | 1.09 (43°/40°) | +0.35 | 0.07 | 1.06 | 15 / 16 | 0.20 / 0.21 | 0.52 |

Ratio and concentration of 1.0 mean no relation to events. Boundary test uses M = events+1 slots per episode.
