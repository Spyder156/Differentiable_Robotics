# Stage 0a probe, partial (local run killed by OOM at the last feature set, 2026-12-19)

100 LIBERO episodes, 18,547 frames, 250 gripper command events (median 2 per episode, max 6).
Sanity: command +1 at frame 40 of episode 0 is followed by finger position 0.040 -> 0.021 over 6 frames (closing). OK.
Mean step norm per block: cls_main 8.68, patch_main 15.25, cls_wrist 14.11, patch_wrist 38.59, proprio 0.017.

Window +-5 frames around events; null = 200 circular shifts per episode; boundary test M = events+1, sigma 0.05.

| feature set | metric | dims | theta near events / elsewhere | mean z | episodes z>2 | concentration | theta in/out (deg) | boundary within 5 fr ours / uniform | lag-1 autocorr |
|---|---|---|---|---|---|---|---|---|---|
| CLS main | identity | 768 | 1.01 | +0.43 | 0.08 | 1.01 | 103 / 102 | 0.22 / 0.21 | 0.05 |
| CLS main | PCA-32 | 768 | 1.02 | +0.43 | 0.04 | 1.01 | 103 / 101 | 0.21 / 0.21 | -0.02 |
| CLS main | PCA-8 | 768 | 1.01 | +0.25 | 0.03 | 1.01 | 102 / 101 | 0.22 / 0.21 | -0.05 |
| patches main | identity | 12288 | 1.02 | +0.97 | 0.19 | 1.02 | 102 / 100 | 0.22 / 0.21 | 0.14 |
| patches main | PCA-32 | 12288 | 1.03 | +0.79 | 0.14 | 1.03 | 102 / 99 | 0.21 / 0.21 | 0.02 |
| patches main | PCA-8 | 12288 | 1.02 | +0.31 | 0.06 | 1.01 | 102 / 100 | 0.20 / 0.21 | -0.05 |
| CLS+patches main | identity | 13056 | 1.02 | +0.69 | 0.11 | 1.01 | 103 / 101 | 0.22 / 0.21 | 0.10 |
| CLS+patches main | PCA-32 | 13056 | 1.02 | +0.48 | 0.06 | 1.01 | 103 / 101 | 0.21 / 0.21 | -0.01 |
| CLS+patches main | PCA-8 | 13056 | 1.01 | +0.23 | 0.03 | 1.01 | 102 / 101 | 0.21 / 0.21 | -0.05 |
| CLS+patches wrist | identity | 13056 | 0.99 | -0.21 | 0.01 | 0.99 | 105 / 105 | 0.21 / 0.21 | 0.04 |
| CLS+patches wrist | PCA-32 | 13056 | 0.99 | -0.18 | 0.00 | 0.99 | 104 / 105 | 0.20 / 0.21 | -0.01 |
| CLS+patches wrist | PCA-8 | 13056 | 0.99 | -0.14 | 0.00 | 0.99 | 104 / 105 | 0.21 / 0.21 | -0.03 |
| proprio | identity | 8 | 1.86 | +1.61 | 0.40 | 1.62 | 14 / 8 | 0.32 / 0.21 | 0.61 |
| all (block-scaled) | - | 26120 | not run (OOM) | | | | | | |

Reading. Frozen DINOv2 steps between consecutive frames are ~100 degrees apart everywhere: at 10 fps the visual
latent's frame-to-frame change is jitter-dominated and carries no detectable direction structure at gripper
events, with or without an unsupervised PCA metric. Proprioception alone does carry it: twice the turning near
events, 40% of episodes significant, smooth (autocorr 0.61), boundaries land within 5 frames of an event 32% of
the time against 21% for equal-length chunks. Nothing here is learned; this is the starting point P must improve.
