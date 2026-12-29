# Short-instruction transfer

This study tests whether a motor can apply its learned timing to a short manipulation instruction it has never imitated. It compares four deployments at a shared budget of two ordered plans per complete twelve controls.

| Motor training | Second plan |
| --- | --- |
| Fixed | Control 6 |
| Direct score from enriched memory | Sampled conditional gate |
| Full-dimensional turn in enriched memory | Sampled conditional gate |
| Same turn-trained weights | Control 6 |

The two complementary folds each contain five tasks per LIBERO spatial, object and goal suite. The fixed native initialization is 27. Each policy attempts all 30 tasks, so every task is both a held-out transfer case and an included-instruction positive control with a different fit. The split balances source and destination instructions by suite and broad target category. Spatial choices share bowls and destinations. Generalization here concerns instruction identity and layouts within known benchmark distributions. The frozen visual encoder has past robot-image exposure. This experiment holds out motor action examples, including those used for optimization, validation and normalization.

The design module lists all suite task indices and their actual demonstration IDs. The trainer instantiates the physical-time motor from scratch for each fold, trial seed (11, 22) and training method. The model consumes an external camera's 2,304 coordinates, timestamps, measured fingers and arm state, prior applied actions and an instruction vector. Training histories come exclusively from one fold. All conditions receive the same sampled source windows, loss budget of 6,000 × 20, and four source-only selection checkpoints. The rollout checks each instruction name at native reset, applies the actual motor commands, and retrieves named-contact truth afterwards. Geometry and direct gates share the case-, phase- and block-indexed random draw. A fixed-six query launches at controls 0 and 6 in each full block. The five permitted adaptive second launches occur at 2, 4, 6, 8 and 10. Native terminal successes determine episode length, so an incomplete last block can use fewer queries.

The source worker uses an installed copy of the physical-time, joint-chunk and attention-actor studies. Expose their modules on PYTHONPATH. Run design.py ROOT SOURCE_ROOT and then train.py ROOT. The deployment worker uses the frozen camera and inputs assets, the published fold protocols, immutable fitted weights and locks in each fold. Run rollout.py ROOT --port PORT --width 8. The sync script archives files and transfers only weights whose source receipt matches their SHA-256.

The final HDD study contains recovery/ (source locks, manifests and fitted checkpoints) and policy/ (every actual simulator trial). Run score.py HDD_ROOT --seeds 1 to verify the primary paired panel. Use --seeds 2 to include the precommitted independent fit. The verifier reconstructs every applied control from its emitted plan, checks every paired reset and entire common command prefix, identifies named bilateral lifts at 25 mm and sustained lifts over three ticks, reads whole native task success, and computes paired task-cluster uncertainty. Run viewer.py HDD_ROOT --seeds 2 to build a local camera reader showing the four methods on the same task and source/exclusion condition. Each recording retains its true duration and native frame timestamps.
