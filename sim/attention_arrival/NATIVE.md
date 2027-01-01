# Native arrival observation experiment

The public π0.5 LIBERO policy proposes ten actions. Its ordinary goal-conditioned attention pass runs at control 0 and every eight controls thereafter. Four controls after one preregistered launch, each independently reset trajectory receives one assigned treatment. The original subsequently scheduled query still executes on its original calendar.

| Treatment | Input to the intervention | Commands actually available for execution |
|---|---|---|
| Carry | The ordinary launch plan | Original slots 4–7 |
| Cached second pass | The original launch’s cached attention state | Revised slots 4–7 |
| Refresh | Current exterior and wrist cameras, robot state and instruction; one additional π query | New proposal’s slots 0–3 |
| Arrival | Fresh camera pairs at launch, launch+2 and launch+4; current robot, executed controls and original plan | Fresh adapter’s revised slots 4–7 |
| Stale | Original camera pairs at launch−4, launch−2 and launch; same non-image input contract as arrival | Stale adapter’s revised slots 4–7 |

The learned adapters predict six remaining commands. Slots 8 and 9 expire before they can execute under this fixed-eight deployment. All arms pay one ordinary observation inspection when the opportunity is reached. The cached pass has no new camera encoding. Each arrival/stale intervention encodes three camera pairs. The two learned adapters have different fitted weights. The same-weight offline camera substitution in `decoder_replay.json` measures command sensitivity to replacing just the arrived images.

The source enrollment covers 288 cases and the separate native validation covers 72 cases. Both compare four alternatives. The official held deployment compares all five alternatives on every one of 66 cases, yielding 1,770 real terminal trajectories. New adapters use source demonstrations from 18 instructions. Held trials cover 22 other instructions at layout 32, each under neutral and opposite four-control X pulses. The released proposer has historical LIBERO exposure. A single fork time per case is supplied by the registration. Unreached cases remain in whole-enrollment outcomes.

## Evidence on the HDD

Paths below are relative to `attention_arrival/native`.

| File | Contents |
|---|---|
| `deployment.json`, `producer.json` | Registered order, identities, model and simulator digests |
| `raw/{fit,validation,test}/<id>__<arm>.npz` | Applied and requested commands, complete robot states, exact camera digests, paired sampled views, issued proposals, selected slots and official terminal goal |
| `forks/<split>/exposed/<id>.npz` | Inputs through the decision, with nine observed stereo frames, launch frames, robot and executed commands |
| `forks/<split>/{rewards,verified,outcomes_summary}.json` | All paired native achievements, candidate equality, paid calls and task-cluster intervals |
| `forks/<split>/decoder_replay.json` | Independent replay of the actual neural revisions on every strict, reached case |
| `duplicate_native_comparison.json` | Agreement with the earlier, independent native worker on 198 common treatment executions |
| `presentation/index.html` | Offline viewer of both actual cameras and all five terminal trajectories for every held case |
| `held_release_authorization.json`, `archive_manifest.json`, `verified_storage.json` | Independent choice locks and verified output lineage |

`native_register.py` freezes enrollment before simulation. `native.py` runs the actual interventions. `native_archive.py` copies producer checksums and protected held envelopes to HDD throughout collection. `native_audit.py source` reconstructs applied commands and checks prefix identity. Its `held` mode requires both 66-row choice receipts and verifies the common model-lock digest before decrypting the two held studies. `native_report.py`, `native_replication.py` and `native_viewer.py` read verified local records only. The project-level `attention_resume_20270101/arrival.archived.json` permits worker closeout after independent storage verification; scoring can finish locally.
