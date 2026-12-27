# Precision in the original INERTIA v1c camera

The original checkpoint contains 223 backbone tensors, four scene-head tensors and two region-head tensors in FP32. How a forward pass evaluates those weights determines the precision of the trajectory seen by downstream code.

| Stage | Observed implementation |
|---|---|
| Input | Exterior uint8 RGB is sized to 224 × 224 and normalized to FP32 with the ImageNet means and standard deviations. |
| Original v1c training | Full DINOv2 backbone and both output heads train under CUDA BF16 autocast. The training loop casts the resulting embeddings to FP32 before the straightness, temporal pace and retention losses; AdamW updates the original FP32 parameters. |
| DINO within autocast | Forward hooks on the checkpoint's actual pipeline recorded BF16 patch projection, Q/K/V/O projections and MLP linear outputs. Layer-normalization and residual block outputs were FP32. This is mixed-precision execution. |
| INERTIA output heads | The 768 → 512 → 256 scene head and 768 → 128 region head produce BF16 inside autocast. Pooling yields sixteen region cells. The concatenated 2,304-dimensional output is already rounded to BF16. |
| Legacy task feature export | Feature export uses the same BF16 autocast, casts the result back to FP32 and stores it as FP16. On the traced image that final storage conversion changes zero values. |
| Projection and action input | Source scene and patch covariance is accumulated in FP64. Whitening parameters are saved in FP32. Projected values are calculated in FP32, stored as FP16 and expanded to FP32 before the controller. For Euclidean metrics, whitening has an effect independent of numerical precision. |
| Native recovery policy | The original v1c branch in the recovery benchmark wraps its backbone and both heads in BF16 autocast before passing the vector to the source projection. The Dec28 ACT study primarily uses raw DINO or the new guarded DINO adapter; its actor measurements should not be attributed to the original v1c checkpoint. |
| Precision experiment | Both the analytic camera-translation study and the fresh physical transfer invoke the same frozen original checkpoint. The FP32 path disables autocast and TF32. The matched BF16 path reproduces the literal integrated native camera exactly on the traced image. Isolated trunk, head and storage casts are explicit. |

Sources in the repository are [original training](../train_encoder.py), [original export](../export_trained.py), [source PCA preparation](../dec27_repr/prepare.py), [native recovery inference](../../sim/dec28_recovery/gate.py), [new stage-wise inference](precision_features.py) and [forward-hook audit](precision_lineage.py). The HDD study packet contains `precision_physical/lineage.json` with per-module inputs, outputs, checkpoint identity and singleton parity.

