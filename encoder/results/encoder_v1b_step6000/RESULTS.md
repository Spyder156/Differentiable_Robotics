# Encoder encoder_v1b step 6000 vs frozen DINOv2-B on held-out LIBERO-10 (379 demos)

| metric | frozen | trained |
|---|---|---|
| pause floor | 0.467 | 0.220 |
| 1px shift / next-frame step | 1.38 | 0.89 |
| 1px shift / episode median step | 1.42 | 0.91 |
| bend gap 1: median (p10–p90) | 101° (91–112) | 45° (24–92) |
| bend gap 1: frames < 30° | 0.00 | 0.21 |
| bend gap 1: peak repeatability per task (random = 1) | 1.64 | 2.88 |
| bend gap 1: events near a peak / random | 0.54 / 0.25 | 0.59 / 0.25 |
| bend gap 3: median (p10–p90) | 101° (91–111) | 32° (19–76) |
| bend gap 3: frames < 30° | 0.00 | 0.46 |
| bend gap 3: peak repeatability per task (random = 1) | 1.29 | 2.22 |
| bend gap 3: events near a peak / random | 0.48 / 0.25 | 0.64 / 0.25 |
| bend gap 5: median (p10–p90) | 99° (90–110) | 36° (21–82) |
| bend gap 5: frames < 30° | 0.00 | 0.34 |
| bend gap 5: peak repeatability per task (random = 1) | 1.53 | 1.99 |
| bend gap 5: events near a peak / random | 0.57 / 0.26 | 0.64 / 0.25 |
| bend gap 10: median (p10–p90) | 100° (91–113) | 54° (29–114) |
| bend gap 10: frames < 30° | 0.00 | 0.11 |
| bend gap 10: peak repeatability per task (random = 1) | 1.64 | 1.89 |
| bend gap 10: events near a peak / random | 0.60 / 0.27 | 0.68 / 0.26 |
