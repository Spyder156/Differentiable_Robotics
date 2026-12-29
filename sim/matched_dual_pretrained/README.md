# Timing inside the released π0.5-LIBERO action expert

This is the pretrained counterpart to the matched miniature policy study. All three fine-tuning arms start from the same released OpenPI checkpoint. The original camera and language towers and intermediate action-expert layers stay frozen. Each arm learns a three-observation causal mixer and a rank-16 update to the expert's native velocity projection. The mixer conditions each of the ten denoising steps that generate a plan.

## Data and training

- `source.py register` uses the registered demonstration split and chooses 120 source blocks and 28 independent validation blocks. `capture` and `history` read the original public LIBERO image pairs, robot states and expert commands. No project-trained camera model is needed for this arm.
- `flow.py` extracts intermediate expert representations at the official normalized flow targets. Overlapping candidate launches share noise indexed by absolute demonstration frame. `vision.py` reads both separate camera tower outputs and the instruction/state prompt. The three causal observations are from four frames ago, two frames ago and the current frame.
- `adapter.py` trains each arm for 500 common minibatches of 24 blocks. Every forecast is ten ordered controls. Each arm minimizes full-forecast error plus the error on the executed portions of its plans. At an adaptive decision the differentiable objective marginalizes the causal stopping probabilities. This training signal comes from demonstrations. The separate miniature native-return study learns from actual paired task completions.
- Fixed timing issues two plans at steps 0 and 8 of each full 16-step block. Direct timing scores the latest mixed state. Geometric timing measures the norm of the change between successive normalized 96-dimensional directions with a learned per-coordinate scale. Both adaptive clocks may choose the second call at 6, 8 or 10. Each uses its own trained mixer. This pretrained readout differs from the miniature policy's signed, plan-conditioned readout.

## Execution and checks

`native.py` folds the learned matrix and context bias into the released action-expert projection and calls OpenPI's original sampler. All arms retain the LIBERO checkpoint's original ten-command horizon. The unchanged checkpoint is a fourth physical control. The first native observation must reproduce official sampling within the registered tolerance at the same noise, batching and context. The evaluator reconstructs each submitted command from its real plan and checks every paid launch against the logged online score.

The primary panel uses 40 instructions at official initial state 12, with one layout per instruction. The nominal source-action timing controls use the same initial states. An additional eight-instruction panel reduces the sliding friction of contact geometries to one quarter after initialization. `schedules.py` derives fixed per-instruction schedules from source demonstrations. Its missing-instruction fallback is the global source mode. The pretrained model has benchmark exposure from before this study.

Raw records and checkpoint receipts live on the project HDD in `matched_dual/pretrained`. The current source registry, producer file digests, exact released-sampler parity check, action-expert fits and native scores are stored separately so the page can be rebuilt without a GPU.
