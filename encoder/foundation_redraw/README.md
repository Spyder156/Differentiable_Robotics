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
  replacement. Keep the temporal prefix/suffix decomposition exact. This
  analysis concerns command prediction on expert frames, not closed-loop
  deployment.

Inference intervals resample the ten target tasks and retain all paired
windows and draws. The original single-draw oracle gain is .009104 in mean
normalized command error, with fixed eight at .070664 and hindsight .061560.
The original best tick distribution is 70/31/31/23/45 for ticks 6–10.
These figures alone do not establish stability under new noise.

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
When all 400 redrawn window records have arrived, `results.json`,
`crossed_results.json`, `index.html` and `noise_audit.pdf` present the verified
outcomes. The interactive page exposes native images, true action costs,
diffusion draws, and the crossed prefix/replacement combinations for all
200 windows.

