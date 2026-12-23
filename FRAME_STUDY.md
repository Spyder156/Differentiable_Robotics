# Action representations with and without chunking

The experiment asks whether an encoder and a causal, instruction-conditioned frame mixer preserve the state needed for the next action. A second readout adds movement tokens to the same frame stream. The spatial feature images, checkpoints, paired episode results, and standalone report live on the project HDD under `walkthrough/figures` and `frame_study_20261224`.

## Results

INERTIA v1c substantially regularizes the visual trajectory. On 480 matched interior frames the median turn was 44.7° for INERTIA, 55.0° for smoothed DINO and 101.3° for raw DINO. Seven principal components captured 90% of INERTIA variance, compared with 35 for smoothed and 51 for raw DINO. Across three action-adapted INERTIA frame policies, seven components still sufficed.

| Per-frame input | Unseen action L1, 240 demonstrations | Unseen action L1, 1,183 demonstrations | Held-state balanced accuracy, 240-demo mixer |
| --- | ---: | ---: | ---: |
| Raw DINO | 0.7705 | 0.7395 | 72.2% |
| Smoothed DINO | 0.8075 | 0.7750 | 68.8% |
| INERTIA v1c | 0.7624 | 0.7774 | 52.2% |
| Measured hand direction | 0.5713 | — | — |

These are three-seed mean frame-weighted errors. In the full-data comparison the paired, task-weighted INERTIA-minus-raw-DINO difference was +0.0358 with a 95% task-bootstrap interval of −0.0181 to +0.0876. The corresponding smoothed-minus-raw difference was +0.0379 [+0.0251, +0.0496]. Balanced accuracy and paired ranking answer different questions. INERTIA’s mixed features ranked the held image above its matched counterpart in 92.0% of pairs while scoring near chance at identifying the held state across tasks.

The direction-only diagnostic predicted translation well on demonstrations. Copying the preceding demonstrator command yielded 0.0653 normalized error on the identical unseen frames. Temporal persistence is therefore a strong source of offline predictability. The copied command uses demonstrator history and is not a deployed policy.

The causal geometry forced real decisions. In the frozen credit model the median interior cut was frame 8 or 9 across seeds. With action-adapted weights held fixed, learned timing minus forced midpoint yielded −0.0022 [−0.0036, −0.0009] in normalized action error. Learned timing minus an exact within-episode shuffle yielded +0.0011 [−0.0001, +0.0022]. Changing the duration distribution can help imitation, but the measured alignment with motion has yet to show a benefit.

### Closed-loop outcome

All 63 trained models and all 1,056 scheduled experimental starts were verified. There were 16 successes in 396 familiar attempts and zero in 660 held-out attempts. These are repeated comparisons on 16 distinct initial scenes across model variants and seeds. The existing fixed-ten controller solved five of six matching familiar starts and zero of ten held-out starts. Its architecture and training history differ from the experimental policies.

| Readout | Familiar successes | Held-out successes |
| --- | ---: | ---: |
| Full-split raw DINO, per frame | 1/18 | 0/30 |
| Full-split smoothed DINO, per frame | 3/18 | 0/30 |
| Full-split INERTIA, per frame | 3/18 | 0/30 |
| Jointly adapted INERTIA, fixed clock | 0/18 | 0/30 |
| Jointly adapted INERTIA, learned timing | 2/18 | 0/30 |
| Jointly adapted INERTIA, boundary gradient blocked | 2/18 | 0/30 |
| Same learned weights, forced midpoint | 0/18 | 0/30 |
| Same learned weights, independent timing | 2/18 | 0/30 |

The result supports a temporal-regularity claim for INERTIA. Cross-task object-state recognition and a closed-loop advantage from boundary placement remain unresolved. The next milestone is a camera representation that preserves the temporal gain while recovering a held-state signal that transfers across tasks. A competent familiar-task policy is needed before a further timing comparison can distinguish alternative explanations for failure.

## Design

| Comparison | What changes | What it measures |
| --- | --- | --- |
| Raw DINO, temporal EMA of DINO, INERTIA v1c | Frozen visual input to the same policy design | Whether each representation supports seven-command prediction |
| Recent hand direction and instruction | Privileged simulator hand displacement replaces pixels | How well motion continuity predicts the demonstration |
| Frozen continuation versus action adaptation | Whether the last backbone attention block’s query and value matrices receive action gradients | The effect of action supervision at a matched continuation budget |
| Fixed, direct-credit, detached and shuffled cuts | The placement or training signal of the interior cut in each full 32-frame window | Whether a motion-dependent boundary helps beyond its duration distribution |
| Force midpoint or shuffled timing | Timing changes under the same weights | Whether the trained policy uses where the turn occurs |
| Full training split | Training episodes increase from 240 to 1,183 and updates from 900 to 4,500 | The combined effect of more data and optimization on per-frame control |

The mixer is a two-layer causal transformer. At each time it receives an external-camera feature, pooled instruction features and position within the current block. A direct head emits a seven-dimensional action. The chunked readout predicts a latent destination. At the second decision, an attention operation combines the current frame state with a token summarizing the previous completed interval. The frame-level decoder receives fresh visual feedback at every step. This is a bounded two-token test of the larger proposed layer.

All main comparisons use seeds 11, 22 and 33 and the same 60 familiar and 60 unseen demonstrations. The unseen cohort contains 15,907 frames across all ten LIBERO-10 tasks. Each visual representation uses its native feature dimension and its own train-only input normalization. During adaptation each arm gets 150 additional updates on two 32-frame windows per update. The frame and chunked INERTIA continuations start from their respective trained heads. Full-split controls keep each policy’s architecture unchanged.

The simulator cohort contains 16 distinct initial scenes. These are two initializations for familiar task 0 in each of Spatial, Object and Goal, and two for each of LIBERO-10 tasks 0, 2, 4, 6 and 8. Repeating a start across seeds measures training variability. It does not create new initial scenes. Held-object probes use 54 matched hand poses from 22 tasks, with entire tasks excluded from probe training. Probe states use a single observation plus the instruction because the counterfactual renders have no synchronized alternative history.

## Reproduce

Use the prepared RunPod. Scripts expect `/workspace/aktok`, the existing `/workspace/encoder` modules, cached Hugging Face files and the LIBERO simulator in `/workspace/sim`. Stage the study sources from `encoder/frame_*.py`, `encoder/joint_intervention.py`, `encoder/one_cut.py`, `probe/grasp_state.py`, `sim/sim_client.py` and the corresponding `encoder/run_*sh` launchers in `/workspace/aktok/frame_study_20261224/code`.

1. Run `run_frame_study.sh` for the 240-demo baseline and initial timing training. Run `run_frame_rollouts.sh` to generate the simulator task map, pose probes and paired rollouts.
2. Run `run_frame_adapt.sh` and `run_frame_extensions.sh adaptation` for the two no-chunk adaptation arms and their frozen controls. Run `run_frame_extensions.sh timing` for shuffled training and same-weight switches.
3. Run `run_joint_timing.sh` followed by `run_joint_interventions.sh` to test action gradients through the cut and visual backbone. Run `frame_geometry.py models` after adaptation for the matched geometry probes.
4. Run `run_frame_scale.sh train` and `run_frame_scale.sh rollout` for the full-split per-frame controls. Run `run_frame_reference.sh` for the existing fixed-ten policy on matching held-out starts. Its six familiar starts already exist in the archived reference evaluation.
5. Copy the results to the HDD. Run `python3 encoder/report_frame_study.py /media/raghav/HardDrive1/ActionTokenisation/frame_study_20261224` to regenerate the standalone report from episode-level data.

The study used the existing work pod. Rollout files are atomically updated after each group and can resume at unscored starts. The GPU worker cap and per-output locks allow separate cohorts to share the card.

## Feature images

`artifacts/walkthrough/feature_images.py HDD_ROOT` renders the native pooled spatial outputs. On the prepared pod, `artifacts/walkthrough/dense_features.py OUTPUT.png` uses the full 16×16 pre-pooling grid. With `--adapted models/inertia_adapted_11.pt`, it renders the adapted checkpoint using the original INERTIA basis and display limits. The global CLS token has no spatial location and is excluded from these images. The pseudo-colors encode PCA coordinates.
