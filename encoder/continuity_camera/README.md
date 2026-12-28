# Forcing the INERTIA visual encoder

Open the completed study on the workstation at [/media/raghav/HardDrive1/ActionTokenisation/continuity_camera/index.html](/media/raghav/HardDrive1/ActionTokenisation/continuity_camera/index.html). The article contains physical photographs, gripper command timelines, rotatable visual trajectories, paired effect intervals and raw evidence links.

## Architecture

The original v1c exterior camera consists of a DINO-backed twelve-block transformer, its final normalization, one global 256-coordinate output and sixteen 128-coordinate region outputs. The training program caches the output of block eleven for every time and both measured or optically shifted views. Block twelve, the final normalization, and both projection heads retain their parameters and receive genuine gradients during continuation training. This caching produces the same trainable camera computation as rerunning the immutable first eleven blocks for every optimizer update.

The frame-local camera sees only exterior RGB. The causal GRU motor additionally receives the current measured pose/finger state and known instruction. It predicts arm velocity commands, gripper sign and an upcoming command-sign change at every observed instant. The last demonstrator command defines the supervised switch label; it never enters the model input. The two optical views, frozen consensus teacher and native state scoring are training or evaluation mechanisms, and are unnecessary to deploy the visual tail.

## Experimental sequence

Run the programs below on a 24 GB GPU with the prepared HDD source assets staged on the worker. The original run used PyTorch 2.8, Transformers 5.27.1 and CUDA BF16 for the final camera block. It used 56-image tail tiles, including zero-effect replicated padding for the final short tile, and eight-image tiles in the frozen trunk. Keep the original image normalization and tile both views in the registered order when reproducing the numerical results.

1. `stage.sh` stages the explicit prepared RGB, language and v1c assets. `camera.py ROOT` writes the compact observation cache, image-to-hidden parity audit and locked split manifest. The disposable per-image penultimate activations require approximately 22 GB on the worker. They can be reconstructed from the 40 original RGB shard hashes.
2. `study.py ROOT` fits the 15 primary continuations. `evaluate.py ROOT primary --best` produces results for the final 450 updates and separate source-validation checkpoints. `study.py ROOT --stress`, followed by `evaluate.py ROOT stress --best`, applies the paired threefold penalty stress. `retention.py ROOT` fits the teacher-displacement arms and `evaluate.py ROOT retention --best` evaluates them.
3. `stage_branches.sh` transfers the specified pre-existing native fork recordings. `physical.py ROOT` calculates the linear inverse readouts. It checks the source/validation lock and all seven native actions per scene. On the original worker the `branch.ready` and `retention.ready` marks indicated completed upstream inputs.
4. `use.py ROOT` transplants the first frame, source mean, a causal camera delay or mean finger positions into the exact trained motors. `trajectory.py ROOT` exports the common-axis visual trajectories.
5. `archive.sh verify` hashes transferred evidence on both the worker and the workstation and checks the original RGB/data assets. `verify.py HDD_ROOT` independently verifies task and episode separation, exact switch counts, all camera outcomes and native control evidence. `report.py HDD_ROOT` regenerates the illustrated local report, including the physical fork figure and exact task-clustered intervals.

See [PROTOCOL.md](PROTOCOL.md) for the primary hypotheses and input/label separation, [RETENTION_PROTOCOL.md](RETENTION_PROTOCOL.md) for the additional motion-preserving loss, [BRANCH_PROTOCOL.md](BRANCH_PROTOCOL.md) for the physical experiments and [USE_PROTOCOL.md](USE_PROTOCOL.md) for the inference-only interventions. The existing 40-shard demo archive and historical native groups provide previously collected environments; nothing in this study establishes closed-loop task completion by the trained motors.
