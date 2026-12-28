# Temporal mixing for robotic action sequences

This study trains a temporal visual representation from the actions it helps a robot produce. The exterior image encoder supplies one scene vector and sixteen spatial cells. Instruction-conditioned queries read those cells at every observed frame. The policy also receives measured end-effector pose, finger positions, nominal control time and the previously applied motor command.

The principal comparison evaluates a recurrent mixer, strictly triangular attention, and bidirectional attention across the same twelve *already observed* frames. Every ACT motor predicts twenty ordered seven-dimensional commands and applies the first ten before planning again. These results measure the quality of the representation at a controlled decision cadence. The sibling joint-chunk study tests learnable decision timing.

## Experiment families

| Family | Controlled change | Physical measurement |
|---|---|---|
| Primary · 1,920 trajectories | Eight joint mixer/ACT fits across three seeds, comprising the three basic mixers, task-conditioned temporal patch memory, patch correspondence, causal binding and state- versus action-conditioned feature prediction | Native LIBERO task completion and simultaneous bilateral grasp with a 25 mm rise of a named movable goal subject |
| Visual augmentation · 288 trajectories | Full INERTIA and the same ACT parent, with original compressed cells, an independently trained displacement camera, an ordinary temporal camera with matched physical supervision, and the untouched parent | Matched instruction/start/fit seed |
| Demonstration fragments · 342 trajectories | Frozen causal ACT with learned retrieval of source action sequences, shuffled key/value associations, and untouched parent | Familiar retention and transfer across all ten source-withheld long instructions |
| Historical token revision · 192 trajectories | Same trained weights, newest token, decoder and cadence. Earlier states either incorporate the whole observed window or use their own earlier prefix | Same-start native comparison plus a triangular-model numerical control |
| Five-example instruction coverage · 234 trajectories | Two continuations each receive 25 long-horizon demonstrations. Within each tested instruction, one actor saw five of its demonstrations and the other saw only other long instructions | Fresh native starts, with the unchanged parent on each start |
| Regional cameras · 720 trajectories | Raw DINO, causal EMA-DINO and original INERTIA all supply 17 × 32 values to an identically initialized and trained ACT | Paired whole-task and named-object outcomes plus eight synchronized physical replays |

The actor encodes integer control indices and their observed intervals. The archived LeRobot metadata declares 10 Hz and its stored timestamps advance in 0.1-second increments. The native LIBERO environment runs its control loop at 20 Hz, so playback converts native ticks to 0.05 seconds. The original demonstration simulator dwell is unverified. Every matched motor uses the same index encoding.

The three fit seeds are 11, 22 and 33. The primary full-dimensional input is 2,304 values, comprising 256 scene channels and 16 × 128 spatial channels. The regional camera study uses independently source-whitened PCA coordinates and holds their dimensions fixed for a different question. Original INERTIA v1c fine-tuned the DINO backbone and spatial heads for 6,000 updates on all 1,314 familiar demonstrations (171,996 frames), including the 131 demonstrations later used for motor validation. Original visual fitting excluded the 379 LIBERO-10 demonstrations, although long-instruction demonstration geometry was inspected during encoder development. Its combined training used a centered DINO feature anchor, temporal straightness, stillness, image-change pace and variance/covariance penalties. Raw and filtered DINO use the same frozen public pretrained backbone. An equally robot-trained static-loss backbone was outside the native roster, so the native contrast identifies the delivered representation as a package. New source-only motor training uses the same 1,183 training and 131 validation demonstration episodes on 30 instructions. LIBERO-10 contains ten motor-withheld long instructions. The five-example study explicitly changes this exposure. The original fit log records the historical split in encoder/results/encoder_v1c_step6000/v1c_chain.log.

## Core interfaces

- `AttentionActor(Config(...)).mix(z, q, previous, tick, language)` returns all twelve 192-dimensional enriched states. The five input tensors have trailing dimensions 2,304, 8, 7, scalar and 512 in the primary study. The task vector applies to the entire observation window.
- `actor.plan(memory)[0]` returns twenty standardized ordered commands. `actor.native(pred)` reverses source scaling, clips the six arm coordinates and thresholds the gripper. ACT uses a zero latent during native execution.
- `native.Controller.step(z, q, tick)` records the preceding action it actually emitted, pads history from the earliest available observation, and returns a native command plus the decision memory when a plan launches.
- `native.observe_trial` is the common physical recording coroutine. The simulator is queried for privileged named-contact and goal fields only after the policy finishes its episode.
- Each full checkpoint stores `config` and `state`. The adjacent JSON receipt contains training steps, sampled-window digest, all source-validation scores, selected update, parameter count and checkpoint SHA-256. Consume the checkpoint after that receipt is present.

## Running the source study

The published code contains no weights or private recordings. A study root holds these versioned inputs.

```text
code/{actor,data,register,fit,native,vector,lock_variant}.py
data/multichunk/cache/manifest.json
data/encoder_v1c/features_all/episode_*.npz
inputs/{text_clip.npz,tasks.json,grasp_state.py,dinov2_base_config.json,source_pixels.npz}
inputs/{sim_client,sim_server,server,native_probe}.py
models/
native/
locks/
logs/
```

Use the existing pinned LIBERO simulator and visual-encoder environment. Set `INERTIA_V1C` to the original v1c checkpoint, `BASE_SIM_SERVER` to the canonical simulator server, `LIBERO_CONFIG_PATH` to its public benchmark configuration, and `MUJOCO_GL=egl`. Run these commands from the study root with its sources in `code/`.

```bash
python code/register.py .
python code/native.py parity .
python code/fit.py . --modes gru causal bidi --seeds 11 22 33
python code/lock_variant.py . causal 11
python code/vector.py . causal_11 --width 8
```

Before a native run, verify preprocessing on the archived paired source frames. Every policy arm reconstructs a fresh physical scene. The vectorized camera uses a fixed padded batch; peer-image checks confirm that other environments do not change the encoded output for the calibration set. Experimental records store the complete applied commands, proposals, incoming camera features, robot state, mixed tokens, camera fingerprints, sampled frames and terminal native state.

## Reading the results

`measure.py` verifies every applied command against its recorded ordered proposal. `prefixes.py` checks weight linkage, start state, and measured robot/camera inputs through the first diverging applied command. `live_audit.py` reconstructs actual singleton motor proposals and separately measures sensitivity to sensor substitutions. `supplements.py` and `coverage_score.py` perform equivalent paired analyses for the intervention cohorts. Whole instructions are resampled for uncertainty; paired starts and fit seeds remain within each instruction.

`present.py STUDY_ROOT` produces `site/index.html` with native camera playback, the paper-style architecture figure, motor comparisons and three-axis projections fitted on source observations. Open this file directly in a browser. After the regional run, `regional/page.py REGIONAL_ROOT` produces its companion reader. The DINO and EMA trajectories in that reader use exactly the same physical frames, action tape, PCA axes and display limits. Full-dimensional velocity angles and normalized accelerations accompany the projections. Sampled curves are empirical measurements of continuity and sensitivity.
