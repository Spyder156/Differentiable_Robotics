# December 25 study handoff

The five-hour experiment began at approximately 12:37 UTC and ends at 17:37 UTC on December 25, 2026 (23:07 IST). The deliverables are trained multi-token controllers, paired native evaluation, visual traces, and an internal manuscript. No external submission has been authorized.

## Study directories

| Experiment | Source | Data and final artifacts on the HDD under /media/raghav/HardDrive1/ActionTokenisation |
|---|---|---|
| Primary causal destination tokenizer and pixel continuation | encoder/multichunk, sim/multichunk, artifacts/full_chunks | multichunk |
| Independent single-boundary physical intervention | sim/token_forks | full_chunks_dec25/token_forks_singleton |
| Anticipated destination and duration | encoder/forecast_token | full_chunks_dec25/forecast |
| Manuscript and physical figures | paper | full_chunks_dec25/paper |

The full controller was trained on 1,183 demonstrations. The 131 source-task validation demonstrations determine the thresholds. Ten task instructions (379 demonstrations) are omitted from controller training. Evaluate complete, paired, native cohorts from the recorded protocol, separating source and omitted tasks. The complete cohorts take precedence over any partial favorable result.

## Operations

- The prepared 4090 is the existing shared work pod. Keep it intact. The local tracker contains receipts for the three temporary 5090 workers under full_chunks_dec25/worker, full_chunks_dec25/secondary and full_chunks_dec25/vision. Only the individually receipted workers belong to this study.
- The main 4090 and worker B execute the primary arms in counterbalanced native-initialization partitions. Worker C runs the separately locked shadow controls, including same-device duplicates of their reference policy. Worker D runs the matched image-to-action and INERTIA tests and the anticipation study. See artifacts/full_chunks/PROTOCOL.md and the actual cohort and deployment locks on the HDD.
- Coordinate with the running models, simulator, and evaluation workers before launching jobs. The evaluation worker owns the A/B/C/D native locks, cohort manifest handling, integration with the simulator worker, archival of primary and image-controller traces, and official summary and uncertainty calculation.
- The root-owned single-boundary experiment is the original work pod's /dev/shm/token_forks_singleton with independent single-image processing in each branch. The earlier /dev/shm/token_forks_20261225 results used a batch shape dependent on sibling activity and are exploratory engineering diagnostics. Use the independent rerun for scientific claims.
- The forecast training directory on the original work pod is /dev/shm/token_forecast. Native forecast evaluation runs on D with independently frozen checkpoints; use matching starts for every arm. Check completed per-arm counts before evaluating a wave. Archive all outputs through the local HDD.
- Render the paper with python paper/render.py /media/raghav/HardDrive1/ActionTokenisation. Check the sections against the scored native JSON and inspect the PDF. Keep independent studies, earlier mug experiments, and held-out imitation errors distinct. Place measured limitations in the abstract and discussion.
- At study end, collect final traces, logs and checked results. The per-worker deadline guards in artifacts/full_chunks/finish_worker.py archive native outputs and terminate their own receipted worker. Verify the three pods are absent via the authorized GraphQL helper and record each termination in the HDD ledger. Preserve the shared work pod, stop any study-specific work there after archival, and avoid launching new paid jobs beyond the window.


## Additional execution and audit records

The native anticipation and repeated outcome-routing runs at `forecast_strict` and `repeated_outcomes_strict` are authoritative. The first runs reused a simulator process for successive arms and sometimes produced different first RGB images despite identical starting proprioception. Their incomplete data are archived only for engineering diagnosis. The strict versions allocate one engine per arm, reconstruct and deterministically seed the environment, and compare full simulator fingerprints before applying a control. Frozen policy weights and planned task/start cohorts are identical across these versions. The separate 224 single-block pairs verified matching observed prefixes and full fork states at collection time.

The motor-transfer study in `encoder/motor_transfer` freezes the source-trained boundary policies, then trains a new shared motor policy on target-task demonstrations. Check its distinct native outcome and generalization claim separately. A source scene-matched gripper-clock follow-up, sensor-delay controls, and a frame-local DINO relation-preserving head are also active. Check the study archives and the experimental leads’ status before final reporting.

The local watcher `python -u paper/refresh_study.py /media/raghav/HardDrive1/ActionTokenisation --watch` archives the strict forecast and outcome-router studies plus the target motor study and refreshes the manuscript, HTML brief and research packet on the HDD. Its hard stop is 17:37 UTC. If necessary run the scorer or renderer individually after transfers.

The six-engine repeated-outcome scorer runs on B in /workspace/aktok/multichunk/repeated_outcomes_strict. The identical A launch exhausted memory before producing any strict data. Simulator and evaluation workers also manage a separate public π0.5 motor transfer on C after its mandatory native jobs.
