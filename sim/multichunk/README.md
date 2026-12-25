# Native evaluation of variable-length action tokens

A real LIBERO episode supplies one external RGB frame per action, the instruction, the eight proprioceptive values and the previous seven applied control values. The language-conditioned anchor surface sees the complete causal image history. The learned policy updates its enriched state, decides whether to ask the planner for a destination, and uses destination-conditioned motor feedback to produce the next action. Its initial planner call counts. Each recorded start is the index of the first action executed under the new token.

The native server resets the task to an official LIBERO initial state and settles for ten steps. The episode ends on the environment's success signal or its suite horizon: 220 steps for Spatial, 280 for Object, 300 for Goal and 520 for LIBERO-10. Task IDs are zero-based. The thirty Spatial, Object and Goal instructions appeared in policy training. The ten LIBERO-10 task instructions were excluded from policy fitting and calibration. Prior project work has reported results on this suite. The current native trial definitions and evaluation rules are frozen for each checkpoint.

## Anchoring the motor policy

`native_anchor.py` loads the original `tok7_lang_fixed10` language surface, planner, destination motor and normalization. Use `AnchorAssets().state(task_id)` for each independent episode. Call `state.observe(raw_feature)` for the current mixed state. The original fixed controller can then supply a normalized action through `state.command(10)`. For a learned condition, pass the same mixed state, current proprioception and previous native command to `DestinationController.step`. Convert its output through `assets.native_action`.

The singleton image path exactly preserves the source DINO input strides. An equal-valued tensor built by stacking NHWC images can invoke a different BF16 numerical path at batch size one. The prospective conditions all use singleton image extraction. `parity.py` compares the adapter against the unmodified `sim_eval.py` on Spatial, Object and Goal task 0, initialization 0. All 485 reference commands, their proprioceptive states and sampled images matched bit for bit. Under identical observations, the zero-initialized streaming adapter reproduced the motor commands within 2.4×10⁻⁷. Its three task outcomes agreed; one successful rollout took one extra simulator step.

## Native artifacts

Run `code/rollout.py` from `/workspace/aktok/multichunk`. Set `HF_HOME=/workspace/aktok/hf` and `PYTHONPATH=$PWD/code:/workspace/encoder:/workspace/sim`. Example for a previously registered checkpoint and cohort:

```bash
python -u code/rollout.py --kind learned --model geometry_s11_native \
  --weights models/geometry_s11.pt --seed 11 --schedule native \
  --manifest protocol/wave1_b.jsonl --lock protocol/locks/geometry_s11_native.json \
  --parallel 4 --port 17200
```

Rows and evidence live under `native/test/<condition>/{rows,traces}/`. Each row contains suite/task/init, instruction, seed, GPU UUID, initial camera-and-state digest, task success, native steps, planner calls, full token lengths, and checkpoint hash. The NPZ contains all native actions and pre-action states, the final state, every chunk start, its commitment, each gating score and threshold, the surface embedding and enriched mixer state, plus stride-eight real camera snapshots and a terminal image. Exact-quota runs verify four launches in every completed 40-action block. For an early-success or horizon-truncated block, the row records its observed calls.

`--inertia` enables the frozen INERTIA class-plus-spatial features for fusion checkpoints. `--inertia --mask-inertia` executes their same-weight masking control. Each matched policy comparison assigns a given task/initialization to the same GPU. Cross-device reference starts permit inspection of hardware-induced trajectory drift.

The dedicated 5090 also reproduced the stock controller exactly on the same three episodes. Comparing 4090 and 5090, the initial camera frames and robot states agreed, while the largest first-action coordinate difference was 0.00310. Every reference episode terminated with the same outcome and step count across devices. Two separate 5090 hosts reproduced the complete stock action, state and camera trajectories exactly. The native loaders on these two hosts used CPU and CUDA builds of PyTorch 1.11.0; the shapes, dtypes and every value of all 2,000 official initial states agreed. The checkpoint comparisons keep each task and initial state on one GPU. The machine-readable record is in [native_parity.json](../../artifacts/full_chunks/native_parity.json).
