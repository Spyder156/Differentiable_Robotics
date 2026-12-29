# Physical time in a geometric action policy

This study tests whether the full-dimensional path used for action chunking tracks real observations, and whether learning that path improves manipulation. It compares within-window reinterpretation with the sequence of previously emitted latent endpoints. Both clocks share the same type of revisable action decoder.

## Open the findings

The verified evidence archive lives on the research HDD under `ActionTokenisation/overnight_physics/physical_time/`. Open `reader/index.html` locally. The portable `physical-time-reader.zip` contains the camera atlases, three-way independent replication, full paired estimates, trial tables and publication figures.

`report.md` gives the architecture, finite-turn definition, training objective, native success counts and task-cluster intervals. Individual real trajectories and proposed controls are in the full archive.

| Question | Archived result |
| --- | --- |
| Do duplicate sensor records invent a turn? | `audits/`, `cadence/`, `precision/` |
| Can the motor still respond to a held command at the same current physical time? | `held_command.json` |
| Is the path low-rank, and does it read the goal or gripper? | `ranks/`, `conditioning/` |
| Does the geometric actor beat fixed, direct, and its own fixed clock? | `native_summary.json`, `native_trials.csv` |
| What if only the original motor's ordinal clock signal is removed? | `clock_only/summary.json` |
| What survives when state-independent durations use the exact same per-candidate random draws? | `common_hazards/published.json`, `common_hazards/matched_trials.csv` |
| Does the observed training effect carry to independent layouts? | `fresh_replication/published.json` under `populations.strictly_fresh_35` and `populations.all_40` |
| Does a direct learned training clock yield the same motor gain at fixed cadence? | `direct_fixed/published.json`, `reader/direct.html` |
| What evidence distinguishes grasp and release on the same trajectories? | `event_timing/summary.json` |

## Reproduce the experiment

Use a prepared RunPod worker with the original LIBERO physics installation and frozen v1c camera pipeline. The experiment root is `/workspace/physical_time`. The source fork and exact runtime inputs are identified in `fork_verified.sha256`, `environment.json` and `protocol.json`.

The source inputs are the immutable whole-episode manifest under `data/multichunk/cache/`, the per-episode 2,304-dimensional frozen frames, state and actions under `data/encoder_v1c/features_all/`, and the original ACT implementation and assets under `actor/`, `legacy/` and `inputs/`. The common historical recording set is `legacy_tapes/native/fixed_11_fixed/`. Every active scientific condition identifies its weight digest in its lock.

1. `protocol_time.py` registers the source data, architecture, cohort and timings. `fit_time.py` trains six variants at seeds 11, 22 and 33, with matched sample streams and four source-checkpoint candidates.
2. `run.sh parity` checks the native camera against independent source pixels. `run.sh native 0` and `run.sh native 1` execute disjoint official starts under identical hardware. `score_time.py ROOT --complete` checks and combines all 3,600 physical receipts.
3. `clock_only.sh` preserves the historical motor while altering its geometry readout. `common_hazard.sh` uses source-only conditional phase hazards and common random numbers. Each produces 480 further physical executions.
4. `fresh_roster.py`, `crosscheck_roster.py` and `amend_fresh.py` audit historical case metadata. For an exact reproduction use the archived version-two roster and nine weight locks. `fresh_native.sh` runs three arms on 40 layouts across the same three training seeds. The strict-35 population excludes five documented prior exposures. Both registrations and the pre-outcome correction are retained.
5. `audit_time.py`, `rank_time.py`, `cadence_time.py`, `precision_time.py`, `conditioning_time.py` and `events_time.py` use common frozen observation histories. `reader_data.py`, `paper_figures.py` and `assemble_report.py` build the portable evidence packet.
6. `archive_time.py seal ROOT` creates the per-file manifest. `archive_time.py verify LOCAL_ROOT` rechecks its payloads independently. The worker retirement receipt is separate from scientific output and records the verified absence of that allocation.

Every native policy receives external vision, a language instruction, measured eight-dimensional robot state and the previously applied seven-dimensional command. Native grasp and task predicates are read only for post-execution scoring. Every complete block contains two action-sequence launches in twelve applied controls. Actual decoder queries, candidate checks, attention windows, terminal partial blocks and command traces are retained.
