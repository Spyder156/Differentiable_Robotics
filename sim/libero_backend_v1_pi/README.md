# Native full-size π0.5 benchmark

The held roster contains 40 LIBERO instructions, each at official placements 17 and 43. All 40 instructions contribute demonstrations. Every one of the nine primary cohorts uses the same 80 resets and case-specific noise seeds. A separate source roster at placements 3, 13, 23 and 33 supplies the 240 actual terminal-return trajectories.

The three policies are the ordinary from-random action model, that same action model with a terminal-trained Gaussian noise law, and a temporal mixer with a terminal-trained noise and timing law. The fixed schedule launches twice per ten applied controls, at phases zero and five. The learned timing policy launches at zero and once between phases two and eight. Live traces record all openings, the proposal issued at each one, the proposal index executed on each tick, actuator clipping, and the official success conjunction. The final partial block can contain fewer calls.

## Physical protocol

The public simulator is pinned to LIBERO revision `8f1084e3132a39270c3a13ebe37270a43ece2a01`. It reconstructs the official task, seeds it with zero, applies the specified initialization and settles for ten controls. Horizons for spatial, object, goal and LIBERO-10 are 220, 280, 300 and 520 controls. Visible inputs are the rotated exterior and wrist cameras, the measured eight-dimensional robot observation and the official instruction, as consumed by each model. The sampler produces ten ordered unnormalized seven-dimensional controls. The simulator receives their componentwise clip to [−1, 1], and the policy wrapper receives the actual preceding control. The model team documents the input use of each backend.

Every policy receives one measured, unedited exterior/wrist pair at tick zero, captured on that exact official state. The official XML processor returns the same initially sampled scene on each reset while LIBERO follows its normal hard reset. Exact physics, solver warm start, controls, gripper/controller state, original initialization, robot q and material signatures must match before the measured pair is delivered. The fresh render is independently compared to the shared picture with a strict maximum difference of one intensity unit per channel. Raw reset, actual 224/56 model-view and delivered camera hashes, changed pixel counts and maxima are retained. The canonical reset fingerprint hashes physics, q and both delivered camera digests. Every subsequent observation is an unaltered live native rendering. One off-roster spatial task 0 / layout 21 reset warms each engine. The final terminal flags must agree with the native termination signal. A successful source-external recorded command tape independently qualifies the endpoint checker.

## Evidence

The designated archive is `libero_backend_v1/pi` within the project HDD.

| Artifact | Contents |
|---|---|
| `held.csv` | Rows with locally rehashed raw trajectory files and matching producer receipts |
| `native/trials/<arm>/stepNNNNNN/<case>.npz` | q, requested/applied commands, proposal/timing traces, both per-tick camera hashes, selected stereo frames, official predicate flags and model provenance |
| `native/trials/<arm>/stepNNNNNN/verified.json` | Producer digest of each of the 80 trajectories |
| `return_evidence/<arm>/stepNNNNNN` | Source command, policy-likelihood, opening and terminal evidence for two on-policy updates |
| `outputs/<arm>/stepNNNNNN/receipt.json` | Full-size base, actual shared initialization, demonstration draw SHA and learned law provenance |
| `primary_verified.json` | Local comparison of the 720 held and 240 source recordings, including exact start agreement, executed proposals and paid calls |
| `timing_fixed5.csv` | Separate, resource-gated final same-weight timing comparison on the original placements |
| `confirmation.csv` | Separate, resource-gated matched primary vs secondary terminal-attention policies at placements 25 and 49 |

The two agents' wall times include environment, controller and checkpoint work. Per-tick materialization times span the policy call until the returned NumPy command is usable on the CPU. The first query is reported separately from later ones. These times do not represent kernel-only GPU utilization.

`audit.py` incrementally adds a result only after its raw transfer and SHA verification. `verify.py` checks all complete primary cohorts, source likelihood payloads, raw commands and official goals again against their receipts. `weights.py` transfers private model bytes directly to the project HDD and verifies reconstructed final leaves against the on-worker receipts. The local byte-restore marker for each complete model is `outputs/{stock,turn}/stepNNNNNN/hdd_restore.json`.

## Lifecycle

The single-use worker has its own name, ledger, host identity and local watchdog. The initialization tape and public tokenizer are separate from the from-random model weights. The worker creates its own source-normalization statistics and private study data. `code/job.sh` takes a shared activity lease for training, evaluation and archived parameter transfers. The guard stops accepting new waves 45 minutes before the reservation expires, and releases the worker after a verified closeout and an idle check. The exact provider ID and verified absence remain under `worker/`.
