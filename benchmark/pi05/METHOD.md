# Full-size π0.5 terminal-credit benchmark

The supervised reference uses the OpenPI `pi05_libero` architecture at commit `215abfb217dbac7d5f1273282331b9b1866c0479`. It initializes all model weights from seed 11, including vision, language and the action expert. The public tokenizer maps instructions to integers. The shared enrollment assigns 20 training and four validation demonstrations to each of the 40 instructions. Training-only state and action quantiles map the physical controls to model units. The registered checkpoints have 128, 512 and 2,048 supervised updates. Each update presents an origin and an arrival action window to the full original flow loss.

This small-batch run uses one origin/arrival pair per update. Both supervised arms use AdamW with global gradient clipping at 1, moment coefficients 0.9 and 0.95, a bfloat16 first moment and weight decay 0.01. The learning rate rises linearly from $10^{-5}$ to $5\times 10^{-5}$ over eight updates. The action validation evaluates the same one ten-control window and sampler draw in each of 160 source-validation demonstrations.

## Ordered actions and observations

The original motor takes the current exterior and wrist image and the instruction. The upstream LIBERO configuration disables discretized state input and the π0.5 suffix omits the separate continuous state token. The geometry arm also uses the measured eight-dimensional robot state and stereo history at control indices $t-4,t-2,t$. Its causal mixer emits 2,048-dimensional states. Both policies can run without the previous commanded action.

At a timing opportunity, the geometric actor combines the three mixed states with its current ordered plan. At each history index, the plan representation carries its elapsed age and masks the already consumed prefix. A learned orientation dependent on that queue and context scores the signed change between the incoming and outgoing unit tangents. The three path points are computed together at the decision. A changing plan age can therefore contribute to a turn even with a stationary camera. All history offsets are measured in indices. The serialized demonstration metadata uses 10 Hz and the simulator control clock uses 20 Hz. The converter writes each source step, so the serialized frame rate alone cannot establish the physical interval between original demonstrations.

At every opening the full ten-step Euler sampler maps a 10-by-32 noise draw into an ordered plan. The native controller converts the first seven coordinates back to robot units, clips each to the actuator bounds and applies one queued command per control. The conventional policies open at phases 0 and 5 of each ten-control block. The geometry policy opens at phase 0 and once more at phases 2 through 8. It samples the decision at phases 2 through 7 while the second opening remains available. At phase 8 the second opening is mandatory. Partial final blocks retain their actual openings.

The supervised calibration records a deterministic threshold on eight source queues. The deployed stochastic hazard combines the threshold with a bounded signed score and an age-dependent prior. The source-credit audit separately counts the actual opening phases on physical trajectories. For paired native resets, every model receives the same recorded exterior and wrist images from that exact physical start at tick zero. Independent raw renders and their differences are archived alongside the delivered inputs. Later images come from each policy’s own physical trajectory.

In the resource tables, each issued plan counts one ten-Euler motor call. Both return arms also compute the conditioning features for their noise law at each opening. Geometry evaluates its 56-pixel history mixer on each eligible timing opportunity. Physical rollout times include these costs.

## Terminal return and likelihood

Let $R=+1$ when every official task goal is satisfied by the terminal control and $R=-1$ otherwise. For issued chunk $j$, let $e_j$ be the actual ordered flow noise and $D_j$ the stochastic continue or open decisions made while its queue was active. The loss for a single episode is

$$
L_{\rm episode}=-\frac{R}{100}\sum_j\left[\log p_\theta(e_j\mid H_j)+\sum_{k\in D_j}\log p_\theta(d_k\mid H_k,Q_j)\right].
$$

Each Gaussian density covers all 320 noise coordinates once. The duration likelihood includes every observed voluntary continuation and the voluntary opening if one occurs. A mandatory opening has unit probability. When an episode ends within a chunk, its recorded continuations still enter the loss. A chunk executed for eight controls receives the same terminal multiplier as one executed for two. Conditional gradients may have different sizes because the observed states, sampled noise and choices differ.

Each return arm begins with a standard Gaussian law. Its learned mean is $0.25\tanh(Wz+b)$ with unit covariance. The conventional return arm conditions the mean on current native image and prompt tokens. The geometric return arm conditions it on its causal mixed history and also learns its signed opening probability. Both score the sampled noise as a fixed observed random variable during differentiation. The deterministic full flow executor remains frozen during each policy-gradient step. This makes the likelihood above the complete trainable stochastic contribution to the physical trajectory distribution.

The two supervised backbones run the same registered source windows, flow-noise draws and training counts. The conventional reference and its return counterpart share the identical supervised stock motor. Each return model uses two batches of 20 whole on-policy episodes per rung, balanced across the four suites. It takes one Adam step per batch. Every episode in a batch is generated and replay-scored with one immutable law. The next batch uses the updated law. Between rungs, the return parameters and optimizer state carry forward onto the newly trained supervised motor. There are no task-phase annotations or intermediate rewards. The terminal outcomes of the 80 reserved evaluation starts never enter an update.

## Attribution and evidence

The primary comparison evaluates the entire geometry package, including extra robot/history input, supervised mixer, timing supervision and learned opening distribution. The final same-weight fixed-five deployment separately measures the effect of timing at the same motor and observation representation. The primary return-only mixer has a trainable full-width causal prefix-mean residual. The separately registered fresh-layout study additionally trains a full Q/K/V/O causal attention residual with the terminal score while preserving the original executor.

Source receipts save per-episode rewards, per-chunk log-likelihoods, actual durations, replay errors and separate reward gradients from noise and timing. A nonzero finite-batch update measures a change in parameters. In a region with effectively constant task returns, it does not by itself show improved behavior. The held endpoint is the paired difference in official whole-task success across the original 40 instructions and two reserved layouts. The resource ledger separates full supervised optimizer time, actual physical source and return-update time, and the exclusive device lease used by each training family.
