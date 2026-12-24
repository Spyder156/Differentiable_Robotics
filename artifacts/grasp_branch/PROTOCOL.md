# Prospective grasp-and-recovery evaluation

The policy receives an RGB, robot-state and past-command prefix ending at the first post-closure decision. The two available actions are to continue the current destination or request one refresh. The primary model comparison uses the same native post-closure states and the same 50% refresh budget.

## Decision lock

Training, calibration and held-out evaluation use disjoint base LIBERO initializations. Different perturbations of the same initialization stay in the same group. The policy fits its weights before producing scores for the held-out prefix-only manifest. The score producer and gate receive camera observations, measured gripper/arm state and historical motor commands. They do not receive perturbation parameters, physical contact flags, object or target poses, native success, scene IDs as features, or future observations.

Every score is defined so that a larger value requests a refresh. `evaluate.py freeze` locks scores, model fingerprints where supplied, and decisions before native intervention results are read. It writes a unique native action list covering both branches on every prefix. Identical decisions across policies reuse one native execution of that branch. This is paired simulation from a shared decision state; the number of policies is not the number of independent episodes. A decision snapshot must include all physics and controller state needed for replay.

The primary contrast compares the multimodal INERTIA geometry ensemble against the free multimodal INERTIA value ensemble at 50% exact allocation. The aperture control tests whether vision and geometry add value beyond the most direct gripper signal. DINO, vision-only, proprio-only, detached-gradient and additional budgets are secondary analyses. All 12 model variants are specified before prospective outcomes. No best-model selection uses this cohort.

Two decision modes are reported.

- **Calibrated threshold** is deployable for one arriving episode. Its threshold and boundary-tie probability come from calibration scores only. Held-out refresh rates can differ. Control cost is reported explicitly.
- **Exact cohort budget** ranks the blinded, held-out prefixes and spends a fixed number of refreshes, breaking ties by a predetermined hash of anonymous trial ID. It is a batch allocation experiment. It does not assume that a deployed robot knows future episode scores.

Controls include deterministic pseudo-random refresh, prior gripper command, and measured finger aperture at the decision. A narrower aperture gets a higher refresh score. Always-continue and always-refresh bound the benefit of changing the overall call rate. The command control tests whether a gripper-close event alone explains prediction. If the executor’s refreshed destination requires privileged simulator targets, the report identifies it explicitly. A separately evaluated visual target predictor can test the remaining deployment gap.

## Measured endpoints

The score is native environment success. A helped pair succeeds only with refresh, a harmed pair succeeds only with continue, and unchanged pairs have the same native outcome under both choices. The potential-outcome oracle takes the better native branch for each pair. It is a competence ceiling.

For a policy spending a fraction p of refreshes, uniform random allocation at the same realized cost has expected return C + p(R − C), where C and R are the native continue and refresh outcomes. The report gives the policy’s win count, captured useful refreshes, harmful refreshes, realized budget, and gain over that expectation. Exact-budget head-to-head differences share the same initializations and counts.

Uncertainty resamples base initializations after averaging within each group. Intervals are conditional on trained weights, sampled perturbations and the recovery executor. Perturbations and repeated policies on an initial scene do not create independent scenes. A constant refresh advantage, zero oracle headroom, or an incompetent executor makes timing or representation claims uninformative. An intervention at one post-closure decision can establish value-sensitive routing at that point; evidence for segmentation along a complete trajectory requires additional decision points.

## Timing extension

A second perturbation cohort on the same unseen base initializations offers four replanning opportunities at lift steps 1, 3, 5 and 8. A policy observes each checkpoint only if it is still following the old plan. The first current score crossing triggers one irreversible refresh. The threshold is fit to the episode-wise maximum of validation scores, then held fixed. Each policy also gets a separately calibrated gate restricted to step 5. A randomized clock uses the empirical validation distribution of the geometric gate’s first decision times and its chance of making no call.

The four trained score functions and the measured-aperture control are specified before observing test outcomes. The lock includes the selected timing for every trial. Native replay executes all five timing choices. Two distinct analyses compare (a) unconstrained first-crossing versus separately calibrated fixed-step deployment and (b) first-crossing versus forcing step 5 on exactly the episodes selected by the first-crossing policy. The latter uses the learned selection set and isolates placement; it is not executable at step 5 when the original selector first fired later. The uniform expectation uses the same marginal distribution of all five choices as the measured policy. It controls both call rate and decision-time distribution.

## Reproduction

Run `python artifacts/grasp_branch/evaluate.py freeze --help` for the exact paths and scoring interface. The frozen decision directory is immutable. Run `python artifacts/grasp_branch/evaluate.py analyze --lock LOCK --outcomes NATIVE.jsonl --out REPORT` only after all prospective actions have physically executed. The native outcomes file requires one binary `success` for each unique `(id, replan)`. A mature model should also be evaluated on naturally occurring misses independent of the deliberately balanced intervention distribution.
