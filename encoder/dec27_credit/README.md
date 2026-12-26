# Can a signed turn improve decisions under the active plan?

Six lightweight controllers cross the scalar turn, signed turn, and direct state readout with or without the currently issued ten-command plan. The common GRU reads sixteen causal frames of language-conditioned vision, robot state and previous commands. Each candidate reads the plan only from its issue time. During training the exact two-action contextual bandit objective uses both physically executed branches, rewarding terminal success plus a smaller time bonus. The three seeds see identical examples and updates. Calibration chooses the threshold exclusively on source calibration utility. No new test task informs training.

Archived gripper-event forks compare early (6 then 10 controls) and late (10 then 6) refreshes in one block with a fixed subsequent clock. Fresh online deployment chooses repeatedly from block 2 onward. An asynchronous frozen motor supplies real plans, with two calls per complete 16-control block across all conditions. The active input in this study is the motor's proposed command sequence. The separate original-controller study can use a 256-coordinate latent destination.

The primary fresh panel reuses the previously registered twelve instruction texts with new initialization indices 11 and 29. The signed ensemble with plan input is specified before fresh rollouts, regardless of the retrospective score. Comparators include direct, scalar, fixed eight, and delaying signed decisions by a complete block. The shifted clock preserves the two-query block budget, with small differences in realized end-of-episode calls possible. Report paired success by instruction and scene, observed query counts and steps. The represented transfer is to held-out instruction texts on a known simulator and an independently pretrained frozen motor.

Run prepare.py on the archived contact_forks root, run clock.py train before clock.py evaluate, stage the checkpoint and online.py with the repository's encoder/foundation_clock/native.py runner, and use a fresh registered native panel. The source archive and generated results live under ActionTokenisation/dec27_credit on the research HDD.

## Additional controls

The latent-destination study reconstructs each candidate split with the original feedback controller. It crosses the true issued destination with three matched timing readouts and evaluates on 4,896 demonstration windows from 379 omitted-task episodes. The anticipation control predicts four-tick state change under the active destination and supplies its causal residual to each readout. Both report downstream control error on demonstrations.

The small-data study fits the signed and direct two-mug readers under standalone per-request reward regression. At each source budget it retains all crossed goal/approach configurations for fair visual training and two fixed calibration layouts. It records the identities and hashes of all 24 checkpoints before scoring independent new randomized scene states. See learning_curve.md for the prespecified primary outcome.

After deployment, run panel_report.py on the archived native traces. It checks reset and camera fingerprints, initial command parity and the planner-call allowance in each complete block. profile_runtime.py separately measures warm, single-sample latency on a matched episode. The local research page, replay, and portable packet can be rendered from the experiment archives with these commands from the repository root.

```bash
study=/media/raghav/HardDrive1/ActionTokenisation
python encoder/dec27_credit/panel_report.py "$study/dec27_credit"
python paper/dec27_native_view.py "$study/dec27_credit"
python paper/dec27_turns.py "$study/dec27_outcome/prospective"
python paper/dec27_grasp_figure.py "$study/dec27_outcome/prospective"
python paper/dec27_decisions.py "$study"
python paper/dec27_packet.py "$study"
```
