# Surface probe v2, LIBERO task 0: put the white mug on the left plate and put the yellow and white mug on the right plate

38 demos. Bend at gaps 1/3/5/10 frames, no smoothing. PCA-20 explains cls 0.81, pixels 0.80 of variance.

| vector | gap | median bend | p10 | p90 | frames <30° | frames >90° | repeat (arc) | repeat (time) | event hit / random (side check) |
|---|---|---|---|---|---|---|---|---|---|
| cls | 1 | 107° | 95° | 119° | 0.00 | 0.96 | 1.06 | 0.76 | 0.32 / 0.25 |
| cls | 3 | 101° | 88° | 114° | 0.00 | 0.86 | 1.59 | 1.24 | 0.56 / 0.25 |
| cls | 5 | 100° | 87° | 113° | 0.00 | 0.84 | 1.50 | 1.50 | 0.53 / 0.25 |
| cls | 10 | 102° | 89° | 117° | 0.00 | 0.88 | 1.65 | 1.24 | 0.46 / 0.24 |
| cls_pca20 | 1 | 103° | 79° | 126° | 0.00 | 0.76 | 1.24 | 1.12 | 0.38 / 0.25 |
| cls_pca20 | 3 | 91° | 67° | 117° | 0.00 | 0.51 | 1.69 | 1.25 | 0.54 / 0.26 |
| cls_pca20 | 5 | 88° | 66° | 114° | 0.00 | 0.45 | 1.65 | 1.35 | 0.55 / 0.25 |
| cls_pca20 | 10 | 93° | 72° | 119° | 0.00 | 0.57 | 1.65 | 1.29 | 0.50 / 0.25 |
| centres | 1 | 83° | 46° | 126° | 0.01 | 0.42 | 1.18 | 1.12 | 0.46 / 0.26 |
| centres | 3 | 63° | 30° | 112° | 0.10 | 0.23 | 1.47 | 1.24 | 0.51 / 0.25 |
| centres | 5 | 61° | 29° | 113° | 0.12 | 0.22 | 1.41 | 1.18 | 0.51 / 0.25 |
| centres | 10 | 73° | 34° | 129° | 0.05 | 0.36 | 1.47 | 1.24 | 0.45 / 0.24 |
| pixels | 1 | 41° | 28° | 60° | 0.15 | 0.02 | 3.82 | 1.71 | 0.54 / 0.26 |
| pixels | 3 | 75° | 47° | 92° | 0.01 | 0.13 | 2.35 | 1.00 | 0.37 / 0.25 |
| pixels | 5 | 91° | 65° | 104° | 0.00 | 0.52 | 2.53 | 0.94 | 0.35 / 0.25 |
| pixels | 10 | 105° | 88° | 117° | 0.00 | 0.86 | 1.47 | 1.29 | 0.38 / 0.25 |
| pixels_pca20 | 1 | 18° | 10° | 38° | 0.84 | 0.02 | 4.06 | 1.29 | 0.58 / 0.24 |
| pixels_pca20 | 3 | 43° | 22° | 70° | 0.24 | 0.04 | 3.35 | 1.29 | 0.49 / 0.25 |
| pixels_pca20 | 5 | 65° | 34° | 96° | 0.07 | 0.15 | 2.94 | 1.18 | 0.46 / 0.25 |
| pixels_pca20 | 10 | 97° | 58° | 122° | 0.01 | 0.63 | 2.00 | 1.29 | 0.43 / 0.25 |

repeat = tallest bin of the pooled peak-position histogram divided by the 95th percentile of the same statistic for randomly placed peaks; >1 means the peaks pile up at the same places across demos.
