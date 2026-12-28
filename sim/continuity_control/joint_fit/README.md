# Jointly learned arm and gripper vision inside ACT

Three full-budget training conditions fix which visual stream supplies each actuator. At every action query, the same learned ACT reads the quarter-rate exponential average or the current DINO cells, measured state, task and previously executed control. The split uses the slow view’s six arm outputs and current view’s jaw output. Both homogeneous controls perform two evaluations using their assigned view. Training applies a shared 20-step action reconstruction loss, shared-noise CVAE regularization and the matching arm/finger components of the future-state loss. Each seed uses matched training windows and initial tensors.

Place these sources under `joint_fit/code` in the visual continuity study, together with the established [original trainer](../../../encoder/dec28_policy/train_actor.py), [read-only object recorder](../../../paper/continuity_acquisition/native_probe.py), and [terminal socket bridge](../channels/server.py). The original encoder and ACT sources and historical references are read from the same study configuration as the previous three interventions. No source trajectories or credentials are included in Git.

- `register.py` freezes training, endpoints, physical starts, and controls.
- `fit.py train` sends each selected state dictionary and learning receipt to the `fit.py receive` writer. Each of six independent fits uses 18,000 AdamW steps and the canonical four validation evaluations.
- `parity.py` compares the homogeneous two-stream loss and all parameter gradients with the original trainer, including clipped histories and valid-tail masks.
- `run.py freeze` verifies the hash of every weight, original seed tensors, batch schedule and chosen validation candidate. `run.py send` and `run.py run` transfer the selected weights in memory, then stream physical recordings. `reference.py` independently reproduces two historical complete trajectories before the scored rollout starts.
- `unseen.py` separately scores the 379 withheld task demonstrations after model selection. Native efficacy measures come from the fresh matched physical panel.
- `score.py` audits all native control assemblies, measured states, true goal-object grasps and task success. `present.py` builds an offline native viewer, the complete disagreements list and a figure with the matched actor training design.

The common shell and storage paths used for deployment are separately preserved in the locally verified experiment archive.
