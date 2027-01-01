# Physical intention study

The main cohort covers the 40 spatial, object, goal and long-horizon LIBERO instructions on official layouts 16 and 46. The motor training includes the 30 short instructions. Only the 10 long instructions are held out from that action training. Eighteen short instructions supply policy-gradient returns on other layouts. The remaining twelve short instructions test transfer of reward fitting.

The native server recreates the official scene, sets the enrolled initialization and settles it with ten neutral open-gripper controls. At each subsequent control the policy receives the current exterior and wrist RGB, measured eight-dimensional robot state, preceding action actually applied and the instruction embedding. Success is the official terminal predicate. The independent grader checks terminal predicates, applied controls, launch calendars and both views separately. Grasp, free-object height, predicates and final state fingerprints are recorded after the episode and never enter motor inference.

## Cohorts

| Cohort | Measured comparison | Native trajectories |
| --- | --- | ---: |
| Shared motor | Open-loop command vs closed-loop intention, each at fixed or geometric timing. Three training budgets for seed 11 and the final budget for two more seeds. | 1,600 |
| Within-episode swap | Previous, current or zero intention substituted at control 15 or 75. Every path keeps the five remaining controls before the next ordinary query. | 480 |
| Loss weighting | Equal frame vs equal chunk weight under the same recorded schedule for each physical start and three training seeds. | 480 |
| Terminal return | Deterministic deployment of three paired terminal-policy-gradient and imitation issuers plus their unchanged prior. All use fixed10 and the same frozen motor. | 560 |
| Reference | Original 9,600-update fixed10 actor through its unmodified RGB-to-command API. | 80 |
| Independent decoder | Separately fitted open-loop and feedback readouts at their common source-selected budget under fixed and geometric timing. | 320 |
| Previous action | Three matched 1,800-update continuations trained and deployed with actual or zeroed prior commands. Eight instructions, fresh study layouts 8 and 32, fixed10. | 96 |
| Separate confirmation | The frozen six previous-action models evaluated on the other 32 instruction identities, one newly selected layout per task. All 192 cases enter a distinct paired analysis by suite. | 192 |

Three separate source smoke-test episodes qualify the warm parent. They do not enter any case estimates. The learned geometric clock commits at the start of each 20-control block and once more between phases 5 and 15. Fixed10 spends exactly the same number of calls in every completed block. Partial final blocks and success-dependent episode lengths are retained, so actual total calls differ across policies. All 7D controls execute the actual native actuator mapping.

A swap reproduces the same baseline command tape up to its specified control while rebuilding the actor’s causal history. The receipts distinguish agreement of physics, exterior view, wrist view, robot state, applied commands, issued codes and contemporaneous mixed state. Every enrolled outcome remains in the main comparison. The reached, strictly identical subset is reported alongside it.

## Reading an archive

- `native/roster.json` and the panel manifests give enrollment and checkpoint selection.
- `native/trials/<arm>/<case>.npz` holds the applied and requested 7D commands, issued plans and intention vectors, measured q, both per-control RGB hashes, synchronized display images, absolute fork times, whole-task goal, passive grasp/rise/predicate arrays and checkpoint SHA.
- `native/digests` contains the producing worker's per-record byte counts and SHA-256. The HDD mirror independently recomputes both.
- `native/audit` holds independent goal, launch, named target and prefix checks per arm and case. The named acquisition endpoint uses a free target explicitly named by an on/in goal, bilateral grasp and at least 25 mm of height gain over its settled reset. Recovery requires an initial held lift followed by four ungrasped controls and two renewed grasp controls on that object.
- `native/decoder_verification` re-evaluates the frozen CPU decoder on every archived mixed observation and active token. It reports continuous-command discrepancies and sign changes at the gripper separately. This is a downstream motor replay. Per-tick high-resolution image hashes and five-tick stereo display frames document the original rendered stream.
- `native/comparisons.json` contains task-paired estimates and 10,000 instruction-cluster bootstrap intervals. Pooled estimates also resample the three training seeds. The small number of independent seeds limits precision.
- `native/reader/index.html` shows the synchronized actual exterior and wrist views, control clock, outcomes and query count. A 64-pixel display frame represents the last archived render at or before the selected control.
- `native/no_prior/roster.json` and `native/no_prior/verified.json` identify the distinct sixteen-start supplementary cohort. No motor shares precomputed robot/history features between the ordinary and input-restricted conditions.
- `native/no_prior_confirmation/roster.json`, `native/no_prior_confirmation/verified.json` and `native/no_prior_confirmation/reader/index.html` contain the prospectively enrolled follow-up, its physical receipts and synchronized camera playback. Its comparison remains separate from the pilot.
- `native.archived.json` certifies all 3,808 native traces after the raw bytes, independent case-level audits, CPU replay, aggregate summaries and reader are present on HDD.
