# Training on expected replacement utility

The preceding motor redraw audit suggested a specific failure mode for learned
timing. The first plan is known when the robot starts executing it. Each possible
future replacement is stochastic, but the old training target used just one
realization. A net can learn that realization’s accidental advantage.

This corrective study compares the same instruction-conditioned boundary
architecture under three source supervision regimes. The geometric variant
reads the mean of fixed turn operators at lags two and four from a causal
learned trajectory. The direct variant reads a scalar from an otherwise
matched trajectory. Both commit exactly two plans per sixteen controls.

| Source supervision | Windows | Replacement families per window | Authentic source motor calls |
| --- | ---: | ---: | ---: |
| Single draw | 240 | 1 | 1,440 |
| Expected utility | 240 | 3 | 3,840 |
| Source breadth | 640 | 1 | 3,840 |

The expected-utility target holds each original ten-command initial proposal
byte-identical. At each of five candidate cut times, it regenerates the
replacement twice. The initial action remains common across the three source
cost tables. Within a family, all five alternative replacements use a shared
random seed. The two new families use independent seeds. Training averages
the three *costs*, preserving the complete action sequences of all three
stochastic plans.

Each supervision regime uses the same original 54 source-calibration windows,
three paired optimization seeds, AdamW, 300 updates, batch size 48 and the
same scalar cost normalization. The finite checkpoint and threshold grid is
unchanged. The matched breadth control uses its additional planning calls for
400 fresh source examples while preserving all 240 original examples.

## Independent deployment-cost test

The prospective registration was sealed after the preceding 200-window audit
identified replacement uncertainty, and before any corrective source or test
queries. The independent test reserves eight windows per held-out instruction,
80 in total across 79 demonstrations. One task has seven eligible episodes,
so it contributes two distinct, nonoverlapping windows from one episode.
Every episode is absent from both previous target panels. The first and second
plans are both newly sampled on each of two independent test draws. This adds
960 genuine test motor proposals. The paired task bootstrap resamples the ten
instructions and keeps each window’s two draws together.

No test cost is copied to the fitting GPU until the 18 networks and all six
ensemble prediction vectors are hashed and locked. Test choice uses causal
prefixes, one possible boundary at a time; independent prefix/full-sequence
numerical comparisons check that future observations cannot change it.

## Results

| Supervision | Geometric command error | Direct command error |
| --- | ---: | ---: |
| One replacement draw | .07144 | .07249 |
| Three replacement draws, same windows | .07124 | .07150 |
| One draw, more distinct source windows | .07108 | .07014 |
| Fixed eight | .06966 | .06966 |

Averaging three source replacements improved the geometric point estimate
on each independent test draw. Its overall gain was .00020, with a paired
95% task interval of [−.00027,+.00070]. The direct-head gain was .00099
[−.00062,+.00316]. Against the equal-query expansion in source examples,
the gains for repeated sampling were −.00016 [−.00085,+.00051] for
geometry and −.00135 [−.00714,+.00331] for the direct head.

The three-draw geometric ensemble changed the one-draw choice on only
11 of 80 windows. It waited until the mandatory final tick on 71.
The direct ensemble changed 20 choices and waited until the final tick
on 77. The realized per-draw hindsight minimum averaged .06119. This
cohort supports the earlier diagnosis of replacement noise and leaves
the effectiveness of source-label averaging unresolved. Fixed eight
had the lowest observed error among the prospective choices.

The initial source fit stopped at its strict continuous-score prefix test:
the accelerator's default TensorFloat32 path produced a maximum difference
of .00116 on one geometric seed; all of its discrete cut choices agreed.
Full float32 resolved the discrepancy while preserving the original code,
threshold, optimizer and source data. All 18 models were trained again in
this precision before independent target costs were delivered to the fitting
worker. The final maximum over all models was .000023. The initial diagnostic,
precision receipt and the frozen blind-choices hash
`c5aca4e39c0226994d67521a2f39112bf658f25a9d9920b9d723b3c44f14aba2`
are preserved in the archive.

## Files

- `prepare_test.py` verifies camera, action, task and frame alignment before packaging the fresh expert windows.
- `register.py` seals the panel, original plan hashes, noise seeds, optimizer, training and scoring programs.
- `sample.py` issues real requests to the released π0.5-LIBERO motor and saves the full action proposals.
- `fit.py` trains geometric and direct clocks on the three source panels and freezes blind decisions.
- `score.py` reconstructs the fresh cut costs from the saved action arrays and evaluates those choices.
- `report.py` and `expected.html` display the images, costs, competing causal choices and uncertainty.

The full study resides at
`/media/raghav/HardDrive1/ActionTokenisation/expected_replacement/`.
The original lock SHA-256 is
`a2ff8b03e5632a2637822d8f271e133e1f8d034a66731651609883d464b58f83`.

