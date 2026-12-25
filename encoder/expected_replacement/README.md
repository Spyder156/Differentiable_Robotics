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

