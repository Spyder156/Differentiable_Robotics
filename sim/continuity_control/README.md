# Visual continuity in a closed-loop ACT policy

Three independently registered native studies ask when a robot benefits from recovering current visual detail. All use a frozen ACT motor that launches a twenty-command proposal every ten controls and executes its first ten. LIBERO's actual success predicate is the endpoint. Each study evaluates 12 familiar task identities and independent physical initial states, with a second fitted motor for replication.

## Crossed intervention

An original raw-DINO-trained ACT and its separately trained EMA counterpart each receive the same camera under seven causal filters. The DINO input to the actor is the source-projected 17 × 32 array of scene and spatial cells. The quarter-rate moving average has a mean lag of three controls. A pure three-control delay has the same mean lag and preserves high frequencies. The immediate and delayed restoration conditions temporarily use raw features while continuing the original EMA in the background. The signals are an actual previously issued gripper close and a binary fingertip contact with external geometry. Object positions and task predicates are unavailable to all candidate motors. The second pulse begins twenty controls later and has the same sixteen-frame allowance.

The archive reads the first physical contact with any external geometry, including fixtures. Read-only bilateral contact and maximum free-object rise supplement the native success measure. Prefix audits check commands, measured state and camera through the first planner launch that can receive changed features. They also report whether early termination changes realized pulse exposure.

## Learning a regional gain

The continuous actuator in `adaptive/` blends the incoming visual innovation into an uninterrupted EMA. It learns one gain per region through the frozen ACT action loss using original source demonstrations. Comparators include a fitted static gain with an explicit validation grid, visual-only and visual-plus-proprioceptive gates, a source-mean per-region clamp and both original motor references. The tactile audit is excluded from its inputs.

## Learning the value of a fast observation

The utility router in `utility/` compares six actual alternative bandwidths on the very same source observations. Its training target is the physical command error of each frozen ACT proposal against ten future demonstration controls, including native clipping and the actual binary gripper sign. At deployment it predicts relative cost using only a causal six-observation history, selects one gain, and makes a single ACT plan call. Its global source-calibrated constant, visual-only, frequency-matched scheduler and continuous comparator are tested on another native cohort. A fresh reference sentinel verifies that recomputing the six causal sensor codes at query time preserves the canonical full trajectory.

The native runner streams checksummed packets. `score.py`, the sub-study scoring modules, and `finish.py` audit actual commands, resource budgets, reference parity, task-cluster uncertainty and archive hashes. Local pages replay each robot's own exterior images with the synchronized gripper, contact and filter or plan state. The reports include raw event and action counts, independent fit replication and exact source-label provenance.
