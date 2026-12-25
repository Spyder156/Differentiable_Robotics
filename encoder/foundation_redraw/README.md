# Independent draws of motor-derived cut targets

The published motor is stochastic even for identical observations and language.
A hindsight cut label selects the lowest error among five ways of stitching its
two plans. This audit asks how much of that label is recoverable across genuine
independent π0.5 proposals.

## Frozen panel

The original scaling panel contains 200 expert windows, twenty per held-out
task, covering sixteen commands each. We preserve its exact exterior camera,
wrist camera, state, text, expert commands, source standardization and original
1,200 generated plans. At every window, the five candidate second calls occur
at ticks 6 through 10. Every candidate spends two real calls.

Two new draws use distinct initial-plan and replacement-plan noise seeds.
All five replacements within one draw share their noise. Each independent
draw adds six genuine proposals per window, totaling 2,400 new plans. Seed
namespaces, ordered 64-bit integers, input hashes, all original output hashes
and all source estimators were sealed before any new call. All twelve
geometry/direct ensembles from six source training schedules keep their
original 200 decisions.

## Registered endpoints

- Compute the original hindsight winner's gain over fixed eight using the
  original plans. Keep that cut fixed and measure its gain under both new
  pairs. Report the ratio of the mean gains and task-cluster uncertainty.
- Compare exactly repeated winning ticks to the marginal coincidence rate.
  Also report adjacent ticks, near ties, and the Pearson correlation of
  within-window-centered five-way cost curves.
- Evaluate all frozen geometric and direct selections under every noise draw,
  retaining their actual command costs and their gain over fixed eight.
- Estimate the benefit of averaging two independent label draws before
  selecting a cut, validated against the remaining draw.
- A separate, predeclared crossed analysis assembles all nine combinations of
  the three genuine initial proposals and three replacement families on these
  same expert observations. Estimate how much timing preference variance
  comes from the already sampled initial plan versus the uncertain
  replacement. Keep the temporal prefix/suffix decomposition exact. These
  comparisons measure command prediction on the recorded expert frames.

Inference intervals resample the ten target tasks and retain all paired
windows and draws. The original single-draw oracle gain is .009104 in mean
normalized command error, with fixed eight at .070664 and hindsight .061560.
The original best tick distribution is 70/31/31/23/45 for ticks 6–10.
The same cut saved **.00255** [.00126,.00386] on independent motor draws.
That retains **28.0%** [14.1%,44.3%] of its original measured advantage.
The exact best tick repeated 35.5% of the time [31.3%,40.3%], compared with
21.9% for independent choices from the observed marginal tick frequencies.
The original choice was within one tick in 60.0% of comparisons. After
subtracting each window’s mean cost, the correlation between original
and independent curves was .267 [.111,.372].

## Which plan moved the boundary?

| Repeated sampling experiment | Original winner’s gain retained | 95% task interval |
| --- | ---: | ---: |
| Redraw only the initial plan | 89.5% | 84.5–95.5% |
| Redraw only the future replacement | 38.4% | 23.6–55.8% |
| Redraw both plans | 28.0% | 14.1–44.3% |

The initial sample accounted for 11.5% [9.3%,13.0%] of the draw-dependent
variance in relative cut costs. Variation in the future replacement accounted
for the other 88.5%. This gives a concrete target for the next timing model:
estimate the expected benefit of replacing a plan across multiple possible
future proposals, then evaluate that prediction against independent draws.
Merely selecting the best cut from the mean of two hindsight tables did
not reliably improve on selecting from one (difference −.00035
[−.00118,+.00059]).

None of the twelve frozen learned ensembles had an independently positive
gain over fixed eight with a task-bootstrap interval above zero. For
example, the geometric ensemble trained on 1,920 source windows under the
exposure-scaled schedule saved .00082 originally and cost .00046 more
than fixed eight on redraws (gain interval [−.00232,+.00103]).
The experiment measures prediction of demonstrated motor commands on a
fixed sequence of real observations. Physical rollout success is a separate
endpoint.

## Entry points and archive

`register.py` reconstructs the original costs and freezes the panel and
estimators. `crossed.py register` seals the secondary decomposition.
`dispatch.py` stages the locked packet on the donor-selected RunPod and starts
after the camera placement worker releases. `collect.py` requests real
released-motor actions through its local OpenPI socket. `analyze.py`
reconstructs each cost from the recorded original and independent action
arrays. `crossed.py score` and `view.py` produce the final attribution and
the illustrated choice-by-choice report.

The HDD archive is
`/media/raghav/HardDrive1/ActionTokenisation/foundation_redraw/`. Its
`registration.json` and `crossed_registration.json` are the prospective records.
All 400 redrawn window records passed independent reconstruction. `results.json`,
`crossed_results.json`, `index.html` and `noise_audit.pdf` present the verified
outcomes. The interactive page exposes native images, true action costs,
diffusion draws, and the crossed prefix/replacement combinations for all
200 windows.

