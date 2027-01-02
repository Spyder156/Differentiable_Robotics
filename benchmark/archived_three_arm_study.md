# Archived three-arm LIBERO experiment

This study asks whether motion-based chunks help the robot complete whole tasks as training increases. Test the conventional and geometric policies inside the **same full-size action architecture**. The pilot shortens training. All family members start from the same randomly initialized upstream motor.

Both families retain their native visual encoders. The experiment tests temporal mixing, duration and outcome credit inside these policies. A learned INERTIA initialization would be a separate paired experiment across the same arms.

| Arm | Demonstration loss | Robot's own terminal outcome | When does the robot issue a plan? |
| --- | --- | --- | --- |
| Native | Original action objective | None | Fixed schedule |
| Native + return | Original action objective | One signed coefficient per issued chunk | Same fixed schedule |
| Geometry + return | Original action objective plus the family's registered representation objectives | Same signed coefficient per issued chunk | Causal signed changes in the enriched embedding, subject to the plan budget |

**Primary comparison.** Compare the two outcome-trained arms at the same demonstration exposure, on-policy starting states and optimizer milestones. The native row shows how ordinary imitation performs at that budget. Differences against the native row include the extra on-policy experience. Geometry versus native + return measures the package of representation, timing and their training objectives. Isolating a contribution of timing alone also requires a same-motor timing intervention.

## Training

- **π0.5.** Keep the upstream LIBERO model, image-language trunk, flow action expert, ten-command prediction and ten-step sampler. The native schedule issues a new plan every five controls. The geometric arm adds one full-width context token to the existing prefix. Its causal attention operates at 2,048 dimensions over three observed timestamps. The primary temporal side input uses two 56-pixel camera views, while the native motor sees the two full 224-pixel views. The signed change of tangent is computed before projection onto the learned decision direction. See [the upstream LIBERO training config](../repos/openpi/src/openpi/training/config.py) and [the study protocol](pi05/protocol.json).
- **ACT.** Keep the upstream random ResNet18, 512-wide transformer, 32-dimensional variational latent and 100 ordered action queries. All arms see both cameras and receive robot, finger and task inputs. The benchmark executes the first ten commands between regular queries. A separate fixed-100 operating point can use the same saved weights. See [the model](act/model.py).
- **Whole-episode return.** An episode earns (R=+1) on official task success and (R=-1) on failure. Sample a real stochastic motor input once per issued chunk. Each actual chunk contributes the log probability of that draw and of any voluntary timing choices governing its duration. Forced openings have probability one. A chunk still in progress at the terminal state contributes only decisions that were executed. Multiply their sum by the same (-R/C) for every chunk. (C) is a fixed scale. Replay the original log probabilities under the generating weights, take one update, then collect fresh experience under the updated policy.
- **What “equal” means.** A five-control chunk and a fifty-control chunk enter with the same scalar coefficient. Dividing a chunk's weight over its controls for interpretation would give each of the five controls ten times the weight. The actual gradients depend on the sampled decision and the policy. Training receives a single task outcome and no labels on grasps, mistakes or retries.

## Evaluation

The common registration uses 20 demonstration episodes per task for training and four for validation. All forty LIBERO instructions appear in training. Layouts 17 and 43 are reserved from outcome training. Each checkpoint is evaluated from fresh resets on these 80 starts using the official full task goal and the registered suite-specific maximum episode length. A task solved at least once and a task solved on both starts are reported separately. This panel measures familiar instructions and new outcome-training layouts. It is smaller than a leaderboard evaluation.

Use three milestones on each training curve. Log source episodes, imitation exposure, extra optimizer updates, training GPU hours and actual plan calls. Plot success against both optimizer progress and GPU hours when measured. A partial panel can report the count observed. Paired score differences require all registered starts, exactly matching reset fingerprints and one frozen checkpoint per arm. Bootstrap the forty instruction identities with both initial layouts kept together. The resulting interval is conditional on that training seed.

The prospective π0.5 checkpoints are 128, 512 and 2,048 imitation updates. The ACT speed measurement selected 2,500, 10,000 and 40,000 at batch eight before any held outcomes. Within-family exposure is the basis of comparison. Identical update counts across different policy families would represent different amounts of data and GPU work.

The released π0.5 LIBERO configuration omits discretized robot state in its prompt, and its π0.5 action expert has no separate continuous-state token. The geometric branch can directly use measured finger and arm state as well as history. An observed package gain can arise from that extra information. Running the final geometric policy with its own weights, sensors and sampled motor law at a forced fixed cadence tests the specific contribution of when it opens a new chunk.

## Run and read

Keep datasets, checkpoints and results on the HDD or the designated compute worker. From the repository root:

```sh
archive=/media/raghav/HardDrive1/ActionTokenisation
study="$archive/libero_backend_v1"
python3 -m benchmark.registry "$archive/data/libero_subset/meta" "$study/registry"
python3 -m benchmark.confirmation "$study/registry" "$study/extension/confirmation"
python3 -m unittest benchmark.test_score
python3 -m benchmark.reader "$study"
xdg-open "$study/report/index.html"
```

The family entry points are under [act](act/) and [pi05](pi05/). The reader consumes verified per-rollout CSVs at `act/held.csv` and `pi/held.csv`. Use `--receipts` to supply an explicit file list. Required columns are `family, arm, seed, step, case_id, success, initial_sha256, checkpoint_sha256, raw_sha256`. Optional columns `control_steps, plans, gpu_hours` supply realized costs. The per-case raw archives remain the primary evidence.

## Follow-up experiments

1. If source outcomes are nearly all failures, give both outcome-trained policies identical prefixes of a successful attempt and let them complete it themselves. Only the student's actual chunks receive the final signal. The public-camera and proprioception hashes at the handoff must match the archived execution. Twenty-eight successful source tapes on layout 16 support handoffs 5, 15 and 35 controls before the demonstrated finish. Finishing after a handoff is a training diagnostic. The policy still has to solve the full task from reset for the comparison.
2. Test whether outcome gradients through a trainable causal attention layer help compared with the first π0.5 return layer. Freeze the candidates, training budget and conventional reference before evaluating layouts 25 and 49. Report any added learning or simulator cost.
