# Foundation worker scheduling and pixel-to-clock deployment

The full novel-instruction benchmark runs on its original worker B. Its existing long-horizon plan-only follow-up stays on B. The identical frozen 12-start, 48-episode novel plan-only panel runs once on a separate verified 5090. Its source, policies, text embeddings, 12 prospective starts, historical reference and noise schedule are unchanged. The output at `full_chunks_dec25/plan_native_new/execution_host.json` identifies the physical host. The dispatcher mirrors native records onto B for the existing analysis and archives them on the project disk.

The first released verified worker runs the other-initialization donor schedule. The sparse-camera native trial and diffusion-noise redraw audit reuse that worker in sequence. The plan dispatcher reserves the other released C or D worker for the novel plan panel. The pixel dispatcher waits until the entire preceding sequence on its selected physical worker has released its GPU. Each dispatcher verifies both the study completion record and release of the native worker mutex.

## Physical pixel-to-clock endpoint

The prospective study evaluates ten LIBERO-10 tasks at native start 14 with seed-11 visual encoders and temporal mixers trained on the largest source-only motor-cost panel. Five arms share one released π0.5 motor and the same deterministic noise per query index. Two genuine plans cover each complete 16 applied actions.

| Encoder training | Readout after mixing |
| --- | --- |
| Downstream motor-cost gradient | Multiscale turns / scalar |
| Source-pretrained encoder frozen during motor-cost fitting | Multiscale turns / scalar |
| Fixed-eight timing reference | Uniform eight-control cadence |

The image-enabled runner derives from the original expert-history-clock deployment. It passes each actual external-camera frame to the scheduler immediately before the existing causal boundary decision. The scene embedding, current proprioceptive state, previous applied action, true dual-camera motor input, simulator, action execution and reset paths follow the registered reference. Every fresh physical arm executes independently on the selected host. The new fixed-eight run is also compared through its full endpoint with the original physical fixed-eight reference.

`prepare_pixel.py register` seals the task panel, immutable shared runner and reference hashes. `prepare_pixel.py finish` verifies all four prespecified trained checkpoint hashes. `pixel_replay.py` exercises the trained schedulers on previously applied commands; `dispatch_pixel.py` runs the new prospective closed-loop trajectories. `pixel_evidence.py` audits the executed controls against the actual motor proposals, per-block budgets, common cameras and state, paired outcomes and fixed-eight reproduction. Its final scientific result is `full_chunks_dec25/pixel_native/outcomes.json` on the project HDD.

### Native results and shared-input replay

| Clock | Goals on ten starts | Motor queries | Applied controls |
|---|---:|---:|---:|
| Trained image encoder, geometric turn | 10 | 331 | 2,622 |
| Trained image encoder, scalar score | 9 | 367 | 2,909 |
| Frozen image encoder, geometric turn | 10 | 349 | 2,750 |
| Frozen image encoder, scalar score | 10 | 332 | 2,642 |
| Fixed eight | 10 | 345 | 2,711 |

Task 3 produced the only difference in success. The trained geometric and scalar clocks shared identical commands and proposals until their first different boundary at control 89. The geometric run reached the goal at 244. The scalar run reached the 520-control horizon. On this panel the trained geometric clock tied frozen geometry and fixed eight on all ten starts.

Among the 100 original within-start comparisons, 96 matched on all common-prefix checks. One had a wrist-camera difference with identical applied commands. Three had different applied commands before the clocks chose different boundaries. The independent fixed-eight reference also diverged late on task 9, with the same binary endpoint and duration.

The registered follow-up replayed all three command discrepancies and three matched controls. Two real simulator instances received one shared motor draw per query until the first different boundary. Across 112 shared queries, every consumed front image, wrist image, robot state, noise seed, and ten-command proposal was archived. The three flagged pairs chose identical schedules throughout the replay and finished at the same time within each pair. The apparent 244-versus-259 timing difference on task 3 became 244 versus 244. All three matched controls reproduced their original outcomes and durations. Independent wrist renderings could differ by one intensity level on the same physical trajectory, including at two common motor queries. The external images agreed on those ticks.

Open `full_chunks_dec25/pixel_native/viewer.html` for the 50 independent rollouts and `full_chunks_dec25/pixel_prefix/viewer.html` for original and replayed endpoints with the actual dual-camera motor inputs. Both files run directly from the HDD. The replay selection, 24 verified native files, endpoint report and source are adjacent to the replay viewer.
