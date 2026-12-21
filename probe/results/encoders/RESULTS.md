# Encoder sensitivity test, LIBERO task 0, third-person camera, 10 demos, 240 shift frames

| encoder | dim | same-frame | 1px shift / next | 2px shift / next | angle(shift, next) | median bend g1 | pause floor |
|---|---|---|---|---|---|---|---|
| dinov2_b14_224 | 768 | 0e+00 | 1.04 | 1.42 | 77 | 104° | 0.48 |
| dinov2_b14_448 | 768 | 0e+00 | 0.79 | 1.23 | 81 | 107° | 0.50 |
| dinov2_reg_b14_224 | 768 | 0e+00 | 1.10 | 1.57 | 78 | 103° | 0.45 |
| dinov3_b16_224_timm | 768 | 0e+00 | 1.32 | 1.83 | 80 | 103° | 0.48 |
| dinov3_l16_224_timm | 1024 | 0e+00 | 1.21 | 1.73 | 79 | 105° | 0.51 |
| siglip2_b16_224 | 768 | 0e+00 | 2.29 | 2.79 | 83 | 108° | 0.54 |
| clip_b16_224 | 512 | 0e+00 | 2.30 | 2.69 | 82 | 105° | 0.50 |
| convnext_b_224 | 1024 | 0e+00 | 1.03 | 1.55 | 81 | 101° | 0.48 |
| resnet50_224 | 2048 | 0e+00 | 1.31 | 1.66 | 78 | 105° | 0.52 |
| vjepa2_vitl_256 (2-frame slots) | 1024 | 0e+00 | 0.29 | 0.31 | 86 | 116° | 0.88 |
| pixels_256 | 196608 | 0e+00 | 1.20 | 1.75 | 81 | 93° | 0.26 |
| pixels_32 | 3072 | 0e+00 | 0.96 | 1.89 | 95 | 41° | 0.13 |

'1px shift / next' = how far the vector moves when the image is shifted one pixel, as a fraction of how far it moves to the next real frame (median). 1.0 = a one-pixel shift is as big as a real frame of motion.
