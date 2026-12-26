# Does a change of heading encode the outcome of a lift?

A frozen geometry_s11 mixer received LIBERO’s external camera, goal, measured arm and finger state, and previous command. We collected 60 paired trajectories from ten LIBERO-Object tasks. One initialization per object was a collection pilot. The evaluation covered the other five initializations per object. The named objects were held out from the outcome readout in turn. The upstream policy had been exposed to the LIBERO-Object task family.

## Physical measurement

Each pair replayed the same initial state and identical seven-channel commands. The collector verified exact camera, robot state, and target-height agreement through the onset of the lift. At lift onset the second execution reduced friction on the gripper and target geometries. Labels came from target and hand heights. A usable pair required both hands to rise at least 3 cm, one target to rise at least 2 cm and the other at most 0.5 cm, averaged over the last four observations relative to lift onset. The nominal approach and lift were scripted.

38 of 50 evaluation pairs qualified across eight object types. Both executions lifted milk and orange juice in all ten of their pairs. Both left cream cheese behind in two pairs. These 12 pairs remain in the recordings and physical report.

## Reading the mixer

At the fixed primary readout, 16 controls after lift onset, we computed two consecutive unit headings over four controls each. Subtracting the incoming heading from the outgoing heading gives the signed deflection. We compared its unit vector to success and failure prototypes computed from the other objects, excluding the test initialization index there as well. Source objects and evaluated objects received equal weight. The single-trial score classifies each execution independently. The paired score also knows that exactly one of the two executions lifted the object and assigns success to the higher-scoring one. Chance is 50% for both.

| Readout at control 16 | Single trial | Paired ranking |
|---|---:|---:|
| Signed turn direction | 61.3% | 90.8% |
| Turn size | 53.8% | 56.2% |
| Outgoing heading | 64.6% | 87.5% |
| Full mixer state | 69.6% | 100% |
| Measured finger opening | 100% | 100% |

Before lift onset every readout was at chance. The signed turn’s single-trial accuracy at controls 4, 8, 12, 16 and 20 was 71.7%, 58.8%, 72.5%, 61.3% and 49.6%. Giving the two executions their pair-average robot-state stream while preserving their individual camera streams reduced control-16 signed-turn accuracy to 51.2% (50.8% paired). Sharing the visual stream instead gave 51.2% (100% paired). These artificial input interventions test sensitivity of the frozen representation. Accuracy on recorded inputs is the deployment-relevant measurement. This audit measured outcome recognition, with no online replanning or policy-success evaluation.

## Reproduction

Run `sim/multichunk/lift_pairs.py TRIALS` with the prepared simulator interpreter. On the research GPU, expose the native_anchor, multichunk and tokenizer_train5 modules on PYTHONPATH and the project's existing HF_HOME. Run `encoder/multichunk/lift_outcome.py embed TRIALS EMBEDDINGS`, then `encoder/multichunk/lift_outcome.py score EMBEDDINGS results.json`. Raw camera pairs, enriched states, per-object results and a replay for alphabet soup initialization 07 are in the research HDD's ActionTokenisation/multichunk/lift_pairs directory.
