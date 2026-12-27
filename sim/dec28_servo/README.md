# Closed-loop visual endpoint control

Each trial supplies one exterior camera image of a physically reachable goal. The robot gets four opportunities to choose a primitive. Every primitive executes for four native LIBERO controls. Success requires its final end effector to land within 5 mm of the photographed position and its jaw opening to land within 5 mm of the photographed opening. The originating LIBERO task name identifies the environment.

| Study | Fitted signal | Native comparison |
|---|---|---|
| Frozen motor metric | The observed visual change caused by seven commanded alternatives at each of 240 source starts | DINO and a guarded straightened camera, each with plain or calibrated distance. Action-only inverse policies, open-loop, shuffled calibration, random, hold and demonstrated controls share the native starts. Two further controls isolate the intermediate-goal penalty. |
| Local response adaptation | Same source alternatives, including covariance of the errors observed for different commands at the same starting state | On independent starts, compare a fixed local model, rank-one correction and a learned posterior under unmodified and axis-dependent actuator gains. The camera never receives the hidden gain. |
| Source physical supervision | Measured source-only hand and jaw displacements from matched native images | Compare a camera-coordinate decoder and regional optical derivative readout on another fresh start per task. The shared motor estimates joint changes using source data. At deployment all decisions use only the camera pair, the last commanded primitive and remaining budget. |

The image-goal reference generator and controller are separate. `control.py`, `adaptive.py`, `supervised_pose.py`, and `motion_pose.py` do not use a simulator client. The native harness checks complete starting-state fingerprints, both cameras, measured start history, same-command prefix consistency and exact demonstrated-oracle replay. Source-only model selection precedes each associated native panel. The first physical-supervision follow-up was motivated after some original-study outcomes were available, and uses independent native starts.

The project HDD contains `dec28_servo/index.html`, `dec28_servo/adaptive/index.html`, and `dec28_servo/supervised_pose/index.html`. Open each locally in a browser. Keep `viewer_cases/` beside the main page. The `native/` directories hold lossless camera sequences, full measured robot trajectories, applied primitive IDs, task flags and physical fingerprints. The first study has separate paired task, scene and instruction-cluster analyses. All fitted models, protocols, source receipts and code copies live next to the outcomes.

`protocol.py`, `train.py`, `package.py` and `native.py` register, fit and run the primary study. Supply the root containing the previously prepared `dec28_straight` source camera study. The package command assembles a local compute directory, builds the batched simulator transport from the repository source and verifies existing weights. `native.py run` writes binary native packets on stdout. Pipe them into `native.py receive` on a machine with adequate archival storage. The simulator expects the existing project LIBERO environment and the DINO path must refer to a previously downloaded model. Example commands follow, with paths supplied by the caller.

```bash
python sim/dec28_servo/protocol.py "$ARCHIVES" "$STUDY"
python sim/dec28_servo/train.py "$ARCHIVES/dec28_straight" "$STUDY" encoder/dec28_straight
python sim/dec28_servo/package.py "$STUDY" "$ARCHIVES/dec28_straight" "$PWD" "$EXECUTION"
python "$EXECUTION/native.py" run "$EXECUTION" --dino "$DINO_SNAPSHOT" --port "$SIM_PORT" \
  | python sim/dec28_servo/native.py receive "$STUDY"
python sim/dec28_servo/report.py "$STUDY"
```

The follow-ups have separate registration and source calibration. For adaptive control, run `adaptive_register.py`, `adaptive_fit.py`, then `covariance_fit.py`, each with the archive root. For source-supervised visual control, run `pose_fit.py`, then `motion_fit.py` with the same argument. The supplementary packager accepts `penalty`, `adaptive`, or `supervised_pose` after the primary execution directory is ready. For example, the full adaptive cohort can use a single simulator lane.

```bash
python sim/dec28_servo/package_supplement.py "$STUDY" "$PWD" "$EXECUTION" adaptive
PYTHONPATH="$EXECUTION" python "$EXECUTION/adaptive/adaptive_native.py" run "$EXECUTION/adaptive" \
  --dino "$DINO_SNAPSHOT" --port "$SIM_PORT" --shards 1 --shard 0 \
  | python sim/dec28_servo/adaptive_native.py receive "$STUDY/adaptive"
```

`pose_native.py` assigns the start-22 cohort to two fixed shards. Run `--shard 0` and `--shard 1`, each on its own available local simulator port. `report.py`, `adaptive_report.py`, `pose_report.py`, `trajectory_audit.py`, and `scene_audit.py` read local native packets to regenerate the evidence. Simulator starts, donors, legal commands and all goal sequences are explicit in each `protocol.json`. At receipt, the local archivist checks each transmitted packet against its SHA-256 and verifies the associated frozen launch. Machine-specific worker allocation and file transport wrappers are outside the portable source distribution.

The eight-history mechanism audit shows the real camera and a rotatable 3D projection at each decision in `geometry/index.html`. The full-vector diagnostics separate hand and jaw progress and compare choices at a common action prefix. `endpoint_ranking.py` uses a different question. For each desired goal it takes all nonoracle sixteen-tick endpoints physically measured for the other four goals in the same initial history, deduplicates by command sequence, then measures how well a frozen camera distance selects among them. The camera sees all the resulting pictures for this offline diagnostic. The native goal servo gets to see an action's consequences only after it acts. `endpoint_page.py` renders the desired image and selected alternative outcomes for every goal.

`forecast_audit.py` checks the frozen local action predictions on every distinct state/action edge in those eight histories. For all physically distinguishable sibling actions, `geometry/forecasts.html` compares selection from source-predicted successor codes with selection after observing both true images. It displays the real starting frame, goal and both native outcomes for every pair. This secondary analysis was designed after inspection of the original endpoint and camera-ranking results.

The separately frozen `switches/` study asks whether learning real changes of action improves closed-loop planning. Its two source datasets match the number of physical starts, first and second command frequencies, first four observed controls, and total actions. One repeats every command. The other covers all 49 ordered command combinations in training. Two identically sized visual forward models and two direct inverses run on the same new 12 task/start pairs and four goals per start. `switch_protocol.py` writes source and test cohorts, `switch_package.py` seals source collection and policy deployment separately, `switch_native.py` acquires source records and executes the policies, `switch_fit.py` uses only source data, and `switch_report.py` writes the results and native camera viewer. It requires the portable primary runtime and source episode archive described above.
