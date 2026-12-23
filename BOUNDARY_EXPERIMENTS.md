# Does a better boundary produce a better action?

## Matched training

The first diagnostic used a mixer pretrained on fixed chunks. Here each controller starts from scratch with the same initialization within a feature source and seed. A 96-dimensional causal GRU mixes EMA-filtered visual features and pooled instruction tokens. The planner predicts a displacement from the current mixed state, which summarizes the observation history. The decoder reads the current state and remaining displacement every frame. There is no explicit prior-token history input. This smaller controller makes matched training practical.

Each arm gets 900 AdamW updates with eight episodes per update. Training uses 240 episodes. Each evaluation cohort has 60 validation episodes from the training tasks and 60 episodes from unseen LIBERO-10 tasks. The second cohort uses disjoint episodes from the same tasks and the same training data and seeds (11, 22, 33). Reported errors are normalized action L1, weighted by frames and averaged over seeds. The task bootstrap resamples paired tasks conditional on those seeds.

## Whole episodes

The planner and executor train on their own consistent segmentations. Geometric boundaries use the existing five-frame velocity-change profile with prominence 0.10 on EMA-filtered DINO. The shuffled arm permutes each episode's geometric segment lengths once. Fixed-27 most closely matches the training segment count. At evaluation the switch times are supplied. Geometric and shuffled use exactly the same number of segments on each episode.

| Input and boundary | First unseen cohort | Fresh unseen cohort | Fresh validation cohort |
|---|---:|---:|---:|
| DINO, fixed-27 | 0.9354 | 0.9244 | 0.3996 |
| DINO, geometric | 0.8939 | 0.8839 | 0.3979 |
| DINO, shuffled | 0.8931 | 0.8724 | 0.3994 |
| DINO, fixed-10 | 0.9146 | 0.8907 | 0.3931 |
| INERTIA v1c, fixed-27 | — | 0.8611 | 0.3878 |
| INERTIA v1c, geometric | — | 0.8942 | 0.3863 |
| INERTIA v1c, shuffled | — | 0.8818 | 0.3885 |
| INERTIA v1c, fixed-10 | — | 0.8767 | 0.3804 |

On fresh unseen tasks, DINO geometric used 4.35 segments per 100 frames, fixed-27 used 3.87, and fixed-10 used 10.15. Variable-length training generalizes well in the DINO comparison. Geometric placement offers no consistent advantage over the exactly count-matched shuffle. For geometric DINO, replacing the demonstrated destination with a predicted one increases error from 0.8507 to 0.8839. The corresponding fixed-27 change is 0.8929 to 0.9244. The adaptive destination prediction penalty is comparable in this experiment.

INERTIA v1c uses the cached 2,304-dimensional features with the same temporal filter as DINO and exactly the same geometric labels. Its pretraining saw training-suite validation videos, while LIBERO-10 was held out of encoder training. DINO uses a 13,056-dimensional feature vector, so the input projection also changes size. This comparison measures the available frozen representations. It does not isolate the original motion objective or test an end-to-end INERTIA controller.

## One cut per window

On a sampled 32-frame window, every method chooses one interior cut. During training the adaptive methods use the same soft weights over the 21 splits at frames 6 through 26. In the credit arm, the expected predicted-action loss also differentiates through those weights to the mixer's turn scores. The detached arm blocks that path. During offline evaluation the strongest turn wins. That score uses future observations. The midpoint arm trains and evaluates on frame 16. Absolute errors from the whole-episode and one-window protocols average different sets of frames.

| Input and training | First unseen cohort | Fresh unseen cohort | Fresh validation cohort |
|---|---:|---:|---:|
| DINO, midpoint | 0.8869 | 0.7670 | 0.4292 |
| DINO, detached | 0.9224 | 0.7864 | 0.4319 |
| DINO, credit | 0.8650 | 0.7365 | 0.4294 |
| INERTIA v1c, midpoint | — | 0.7622 | 0.4150 |
| INERTIA v1c, detached | — | 0.7623 | 0.4185 |
| INERTIA v1c, credit | — | 0.7663 | 0.4199 |

On the fresh unseen DINO cohort, credit minus detached is −0.0499 (paired 95% task-bootstrap interval −0.0759 to −0.0194). We also held the trained weights and sampled windows fixed and changed only the cut. In the DINO credit controller, strongest turn minus forced midpoint is −0.00067 (−0.00153 to +0.00031). Almost all of the observed advantage survives forcing the midpoint. This points to an effect of training on the learned controller. The experiment does not localize that effect to the mixer, planner, or decoder.

## Reproduction

On the prepared pod, run the following from the directory containing the encoder scripts. Outputs require a new directory. The aggregate script verifies episode IDs and denominators and writes per-seed and paired results.

```bash
python boundary_comparison.py --out /workspace/aktok/boundary_matched/main_v1
python boundary_comparison.py --eval-offset 60 --out /workspace/aktok/boundary_matched/fresh_dino
python boundary_comparison.py --eval-offset 60 --features inertia --out /workspace/aktok/boundary_matched/fresh_inertia
python analyze_boundary_comparison.py /workspace/aktok/boundary_matched/fresh_dino
```

## Causal rollout protocol

The centered turn score needs later observations and cannot choose a cut at the instant it happens online. For this run, two three-frame displacements ending at the current frame give a causal turn score. A fixed sigmoid maps that score to a stopping probability. Multiplying the probabilities of continuing gives a distribution over the first stopping frame. Training evaluates the expected action cost over that distribution. At inference the controller switches when the cumulative stopping probability reaches one half, with a mandatory cut at frame 26. Each full 32-frame block receives two planner calls. The credit and detached controllers share this rule, initialization, optimizer and training windows. A separate midpoint controller learns to switch at frame 16.

The simulator check uses seed 11, tasks 0, 2, 4, 6 and 8 from each of Spatial, Object and Goal, and initial states 0 and 1. The timing intervention runs the causal-credit model again with the midpoint forced. A previously trained language-conditioned fixed-10 controller serves as an absolute performance reference with a different architecture, training budget and planning rate. The 30 paired starts are a screening experiment.

The online and offline causal rules selected the identical cut on 64 synthetic trajectories. On the first 32 frames of held-out episode 1520, streamed DINO features differed from cached features by 0.76% relative L2. The mean absolute difference in normalized actions between the streamed and offline midpoint controllers was 0.0017.

To reproduce on the pod, use the training command below. Then run the simulator script with the encoder and sim directories on the Python path. Pass the resulting model directory to the simulator and use a separate result path for the forced-midpoint run.

```bash
python boundary_comparison.py --eval-offset 60 --seeds 11 --modes midpoint causal_detached causal_credit --save-models --out /workspace/aktok/boundary_matched/online_v1
```

| Controller | Successes / 30 | Decisions per 100 executed frames |
|---|---:|---:|
| Small controller trained on the midpoint | 1 | 6.37 |
| Small controller with causal turns, detached | 0 | 6.49 |
| Small controller with causal turns, direct credit | 0 | 6.46 |
| Same causal-credit weights, forced midpoint | 1 | 6.38 |
| Earlier fixed-10 language controller | 18 | Fixed interval of 10 |

The strong reference solved 8/10 Spatial, 6/10 Object, and 4/10 Goal starts. The pilot controller is near the floor even with fixed timing. This sample cannot rank online cut rules. It also leaves open how much each change in controller size, training coverage, or horizon contributes to the gap with the reference.

## Project decision

Present the representation result and the same-weight intervention internally now. The action-training objective has a measurable offline effect, and the cached INERTIA representation is promising with fixed chunks. Before an external performance claim, carry the objective into the established feedback controller, reproduce its fixed success, and repeat the timing intervention at matched realized planner budgets across seeds. Evaluate physical motion invariance and object-interaction sensitivity separately if the intended first paper is about INERTIA.
