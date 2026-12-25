# Frame-local INERTIA study

The experiment asks whether a representation can damp camera jitter while retaining task-relevant variation. It uses a frozen DINOv2-base visual backbone. One spatial transformer reads the frame’s CLS token and sixteen pooled patches. It predicts a trainable gain and residual around a linear, source-trained PCA baseline. The output has 256 global and sixteen 128-dimensional spatial channels. The encoder consumes a single image at inference.

## What was trained

- `prepare.py` freezes the episode split and records clean/translated pairs from actual camera pixels.
- `train.py` fits the PCA baseline and the frame encoder on 1,183 demonstrations of 30 source tasks. Training encourages nearby physical states to have similar features, preserves temporal derivatives, and penalizes sensitivity to paired pixel shifts. The relation-loss arm also matches centered similarity matrices across frames and scenes. Its matched ablation omits that objective. Each arm receives 1,200 updates at each of three seeds.
- `readouts.py` fits fixed-capacity action and held-color probes. It uses separate validation groups for checkpoint and ridge selection. The motor probe uses camera history and instruction as its inputs. The separate color classifier uses the visual history of a parallel-gripper mug grasp.
- `evaluate.py` checks model hashes and reports task-held-out geometry, pixel shift response, expert-action error, and decoding of held mug identity. There are 379 demonstrations, 101,469 camera frames and ten task-held-out instructions. The twin color test contains 48 physical histories. Statistics are descriptive of these ten task groups; the encoder and probes trained on this study's source splits. Earlier public foundation weights may have broader exposure.
- `display.py` exports `index.html` with two complete real-camera episodes, six methods, temporal scrubbing, patch features and rotatable 3D trajectories. Whole-episode and spatial PCA axes are fitted only on 64 source demonstrations. To open, double-click the exported `index.html` in the `inertia_relations` HDD folder. No server is required.

## Results

| Representation | Full-space median turn | Within-episode PC1–3 share | 1-pixel change / natural step | Action MAE | Held color |
|---|---:|---:|---:|---:|---:|
| DINOv2 | 101.7° | 64.8% | 1.28 | .726 | 48/48 |
| DINOv2 + causal EMA | 55.5° | 73.3% | 1.08 | .754 | 48/48 |
| INERTIA v1c | 39.6° | 95.8% | .75 | .732 | 48/48 |
| Per-token PCA | 101.4° | 65.2% | 1.13 | .721 | 48/48 |
| Spatial adapter | 100.2° | 71.4% | 1.18 | .722 | 48/48 |
| Spatial adapter + relation loss | 100.0° | 71.2% | 1.17 | .728 | 48/48 |

The new encoder restores directional diversity relative to INERTIA v1c. Its turns remain near 100 degrees. Task-macro action MAE relative to the linear PCA control differs by +.0069 with a task-cluster interval of [−.0124, +.0271]. A one-pixel shift produces a larger change relative to natural motion (+.0314, interval [+.0133, +.0473]). Smoothness, concentration and semantic decoding measure different properties of the representation.

The follow-on full-system study in `../multichunk/frame_fusion.py` freezes the predefined relation seed 11 and separately the linear PCA encoder. For each source, it trains geometric and direct destination tokenizers at the same three controller seeds. A single original DINO forward serves both the anchor and this auxiliary encoder. `frame_fusion_eval.py` checks the frozen weights, compares full held-out streams, and measures the effect of masking the auxiliary features while preserving the actual launches. This comparison is exploratory.

## Reproduction

On the prepared RunPod, place these scripts under `/workspace/aktok/inertia_relations/code`. Include that directory, `/workspace/aktok/multichunk/code` and `/workspace/encoder` on `PYTHONPATH`. Use `HF_HOME=/workspace/aktok/hf` for the locally prepared hub cache. Run `prepare.py ROOT --split train`, `train.py ROOT`, `readouts.py ROOT`, then `prepare.py ROOT --split unseen` and `evaluate.py ROOT`. `display.py ROOT ROOT/code/explorer.html` builds the visual companion. The files `protocol.json`, `freeze.json`, `probe_freeze.json`, `results/summary.json` and the corresponding weights are archived in the `inertia_relations` HDD folder.
