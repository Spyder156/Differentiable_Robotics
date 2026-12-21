# Encoder encoder_v1c step 6000 vs frozen DINOv2-B on held-out LIBERO-10 (379 demos)

| metric | frozen | trained |
|---|---|---|
| pause floor | 0.467 | 0.219 |
| 1px shift / next-frame step | 1.38 | 0.93 |
| 1px shift / episode median step | 1.42 | 0.99 |
| bend gap 1: median (p10–p90) | 101° (91–112) | 40° (21–89) |
| bend gap 1: frames < 30° | 0.00 | 0.30 |
| bend gap 1: peak repeatability per task (random = 1) | 1.64 | 2.91 |
| bend gap 1: events near a peak / random | 0.54 / 0.25 | 0.58 / 0.25 |
| bend gap 3: median (p10–p90) | 101° (91–111) | 29° (16–75) |
| bend gap 3: frames < 30° | 0.00 | 0.52 |
| bend gap 3: peak repeatability per task (random = 1) | 1.29 | 2.21 |
| bend gap 3: events near a peak / random | 0.48 / 0.25 | 0.65 / 0.25 |
| bend gap 5: median (p10–p90) | 99° (90–110) | 34° (18–83) |
| bend gap 5: frames < 30° | 0.00 | 0.42 |
| bend gap 5: peak repeatability per task (random = 1) | 1.53 | 1.81 |
| bend gap 5: events near a peak / random | 0.57 / 0.26 | 0.65 / 0.25 |
| bend gap 10: median (p10–p90) | 100° (91–113) | 50° (26–115) |
| bend gap 10: frames < 30° | 0.00 | 0.16 |
| bend gap 10: peak repeatability per task (random = 1) | 1.64 | 1.83 |
| bend gap 10: events near a peak / random | 0.60 / 0.27 | 0.69 / 0.26 |
