# Causal destination tokenization

The policy predicts a destination when a chunk starts. At each subsequent tick the pretrained feedback decoder reads the newest camera-conditioned state and the stored destination to produce a seven-dimensional arm and gripper command. A learned mixer can request a new destination before the next action. The model can make this decision repeatedly throughout an episode.

## Model roles

| Component | Primary experiment | INERTIA fusion | Pixel continuation |
| --- | --- | --- | --- |
| External camera and task | DINO class plus 4×4 pooled patches, causal EMA of 0.25, frozen CLIP instruction and causal language-conditioned Surface from `tok7_lang_fixed10` | Same anchor and a separate frame-synchronous INERTIA v1c feature | Same input images and task |
| Robot feedback | Current measured EE position, axis-angle, both finger positions, their frame differences and the previous executed OSC command | Same | Same |
| Mixer | Learned visual and sensor projections, causal GRU and 48-dimensional output | Adds a learned projection of all 2,304 INERTIA dimensions multiplied by a selector derived from the task-conditioned anchor | Same mixer continues training |
| Boundary | Fixed ten ticks, fixed angle operator on learned trajectory, or a directly learned scalar from the same recurrent model | Angle and scalar receive identical data and training budgets | Angle model in both continued arms |
| Destination | Frozen plan prior reads the initial scene and previously predicted tokens. A jointly trained residual uses the current enriched state to adjust the proposed move | Same | Same |
| Action | Original two-layer causal feedback decoder uses observations since the selected boundary, the chunk origin and predicted destination | Same | Same |
| Visual weights that receive action-loss gradients | The projections above the frozen original Surface | The added INERTIA projection and selector | Adapted arm additionally updates the actual v1c final attention query and value matrices and CLS/grid heads. Matched control continues with v1c frozen |

The fixed, geometric and directly learned controllers share the same mixer and destination parameter counts within a feature family. The geometric readout uses two causal turn estimates, with lags of two and four observations. The scalar readout uses a learned coordinate of the same representation. Their decision logits also include elapsed chunk age. The primary streaming policy can close a chunk from age 5 and must close at age 18. Launches occur before the action at the boundary tick. The anchor and the fixed arms launch at ticks 0, 10, 20 and so on.

## Boundary credit and evaluation

`train.py` samples three schedules on the same observed demonstration. Over a 60-frame training window it executes multiple consecutive predicted destinations, updates the plan history, and decodes every command. A likelihood-ratio term gives a boundary credit for subsequent action error, using other schedules on the same window as a baseline. An additional term compares refreshing at an eligible observation with continuing the existing plan, scoring up to four subsequent expert commands. Training uses measured demonstration observations throughout. The native comparison separately executes the policy's actions in LIBERO.

A window beginning inside a demonstration starts from the original fixed-ten plan history up to that point. The recurrent observation mixer reads the observed prefix. Within the window the planner uses its sampled history. Native evaluation runs from the first frame to termination on the controller's own history. Destination predictions are detached when entering the frozen planner's history during optimization. Boundary credit includes the subsequent costs of the sampled plans.

The primary arm fits 600 optimizer updates for each of seeds 11, 22 and 33. The validation threshold matches the fixed-ten number of launches on the seen-task validation demonstrations. The optional `quota40` schedule enforces four starts in each complete 40-tick block. The `fixed10`, seeded `phase_random`, zero-token and previous-token switches are same-checkpoint interventions. For the previous-token intervention, the old displacement is expressed relative to the current chunk origin. The original plan is retained for subsequent plan history.

The original episode split contains 1,183 training demonstrations, 131 held-out demonstrations of seen tasks and 379 demonstrations from tasks 0–9, which were excluded from controller fitting. `cache/manifest.json` records individual filenames, task IDs, episode IDs and hashes of the pretrained components. The principal physical evaluation and its prospective condition manifests are maintained by the native evaluation runner. Terminal partial chunks contribute to the call count and are excluded from complete-duration quantiles.

## Files and reproduction

Run from the prepared study directory with the original encoder code and this directory on `PYTHONPATH`. The study root on the prepared pod is `/workspace/aktok/multichunk`. The login machine's archive lives under `/media/raghav/HardDrive1/ActionTokenisation/multichunk`.

```bash
export PYTHONPATH="$PWD/code:/workspace/encoder:/workspace/intent_probe"
python code/cache.py /workspace/aktok cache
python code/train.py .
python code/train.py . --inertia --modes geometry free
python code/audit.py .
python code/offline.py .
python code/offline.py . --inertia
python code/summary.py .
python code/display.py .
python code/representation.py .
```

`models/` and `inertia_models/` hold frozen checkpoints and calibration/hash receipts. `offline/summary.json` compares held-out command errors with paired task-cluster resampling. `display/trajectories.json` indexes actual RGB images, training-fitted three-dimensional trajectories, gripper measurements, gate scores and launch times. `gradient_audit.json` isolates direct boundary gradients on training counterfactuals. `representation.json` compares angle changes and top-three-PC concentration within episodes.

`pixel_train.py` provides the separate matched geometry continuation. It uses up to five train demonstrations from each of 30 tasks and reads whole observation prefixes through the vision and recurrent models. The initial eleven frozen v1c transformer blocks are cached as FP16 activations. Forward values for the prefix use the current last block. Gradients through vision use the 60-frame optimization window. Each arm has the same train examples, initial geometry weights, number of updates, optimizer rate for the mixer and sampling seeds. The adapted arm also has a feature anchoring term. The native runner installs the selected v1c weights in `checkpoint['vision']` for each camera frame. Start this continuation with the existing v1c checkpoint and frozen features available.

```bash
HF_HOME=/workspace/aktok/hf python code/pixel_train.py . --steps 140
```

For online inference, compute the original language-conditioned Surface embedding from the current external image and preceding frames. `DestinationController(checkpoint).step(zt, measured_state, previous_command, inertia=optional_vector)` returns a normalized action and timing information. Apply the anchor's action normalization in reverse and threshold the gripper sign using the original simulator convention. A new episode requires `reset(task_id)`. `fork()` creates new mutable episode state and shares immutable network weights within the process.

`pixel_verify.py` checks the restored full-image encoder against cached last-layer inputs on a real validation prefix, and differentiates its gate score and feedback output with respect to a camera observation. `pixel_offline.py` compares the two sealed continuations on every task-held-out demonstration. `pooled_rank.py` reports global and episode-centered covariance spectra to distinguish concentration within a single episode from shared directions across episodes.

`identity_probe.py` is a retrospective information audit using the separate, previously released twin-mug study. It evaluates whether raw DINO, INERTIA, or measured robot motion can decode the color that the unmodified plan subsequently places. `gripper_timing.py` compares frozen multi-chunk launch schedules with expert gripper-command switches. The causal policy receives the command from the preceding tick, so launches before and after a switch are counted separately.

The exploratory `ablations/` study keeps the primary checkpoints immutable. `credit_control.py` trains a geometry controller with direct boundary gradients stopped and retains the original, untrained geometry. `credit_evaluate.py` measures the preceding gripper command, measured finger positions, or visual input delayed by three ticks **at the gate only**. The destination residual and feedback decoder still receive current observations. `analytic_clock.py` is a deployable hand-coded comparison that requests a new plan after a change in the preceding gripper command and otherwise uses ten ticks, subject to the same four-launch quota and duration bounds. `credit_summary.py` computes paired task-cluster intervals.

`schedule_placebo.py` evaluates each sealed geometry controller with its own cuts, a fixed ten-tick clock, the prior-gripper event clock, and three sets of duration profiles drawn independently from source validation. Each transplanted complete 40-tick block has four launches. Replaying the profiles holds all controller weights and the expert observations fixed. The action-error results and paired task-cluster intervals are in `ablations/profile_placebo/summary.json`.

`frame_fusion.py` and `frame_fusion_eval.py` are a separate exploratory follow-on. The secondary encoder observes the same original, unsmoothed DINO tokens used by the camera anchor. The controller receives either a frozen frame-local spatial adapter or the frozen linear PCA representation. See `../inertia_relations/README.md` for the encoder study and real-episode viewer.
