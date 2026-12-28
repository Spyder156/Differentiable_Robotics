# Goal-matched physical routes

Can the robot carry the order of a pictured movement into its own controls? Two 64-tick videos show genuine robot movements from one physical start to the same final resting configuration. In one pair the hand goes around a quadrilateral in opposite directions. In the other it makes the same two excursions in opposite order. The gripper can change during movement. Both prompts use exactly the same last frame.

## What reaches the motor

| Condition | Goal input | Current feedback |
| --- | --- | --- |
| Five-waypoint reader | Five equally spaced frames interpolated through the route | Current exterior camera, measured robot state, own issued commands |
| Dense direct reader | The full reference video sampled chronologically, including local reference windows | Same |
| Dense geometry reader | Signed areas of the full reference route and its prefix across all 2,016 pairs of source camera coordinates, plus the same local windows | Same |
| Single-token readers | One fixed 96-number action code computed before execution from the pictured route | Same, with access to control time |

The source camera is a 256 × 256 exterior view. Each saved image is 96 × 96. Regional color differences and optical flow yield 1,260 channels, compressed to 64 source-fitted coordinates for the controllers. The single-token geometry reader adds four known phase signals before calculating areas. It can encode both spatial order and timing. The study tests this specific motion sensor. INERTIA, DINO and language embeddings have separate evaluations.

The teacher uses measured position to film reachable references. The candidates receive no desired pose, demonstration commands, object identity or simulator goal. Their 64-tick horizon and control-time input are shared. The measured-reference and demonstrated-command conditions are labeled privileged ceilings. The outcome of interest is hand and jaw route tracking. Each packet also retains the native language-task completion flags.

## Files

- `protocol.py`, `extension.py` and `token_protocol.py` register source and evaluation starts, routes, thresholds and interventions.
- `capture.py` resets the native simulator, records reference videos and transfers checksummed packets. `visual.py` and `encode.py` compute exterior camera measurements.
- `actor.py`, `fit.py` and `calibrate.py` implement the dense controllers and choose one common feedback gain on 15 held-out source layouts.
- `whole_token.py` and `token_fit.py` implement the strict single-token readers and shared action-code motor. `native.py` and `token_native.py` execute every policy from a freshly verified native start.
- `report.py` measures every executed tick, audits exact paired interventions and resamples task IDs for uncertainty. `diagnostic.py` separately tests recognition of physical movement from all 1,260 camera coordinates and all 64 source components.
- `viewer.py`, `figure.py` and `finish.py` generate browsable camera and trajectory replays, a static research figure, and the archive receipt. `diagnostic_report.py` collects the full-sensor order measurements.

## Read an archived run

Open `index.html` in the result directory and keep its sibling `viewer_cases/` folder beside it. The independent one-token cohort has its own `single_token/index.html`. Each page can switch the goal, controller and simulator tick. Drag the physical trajectory to rotate its view. The archive retains the reference video, actual camera observations, applied commands, measured robot state and initial/final fingerprints.

The primary score is every-tick hand RMSE. Whole-route success requires all four physical corners within 12 mm and the final hand position and jaw opening each within 5 mm. A separate stricter score checks jaw timing at all four corners. The matching rule requires the two independently filmed endpoints to agree within 2 mm in hand position and jaw opening and an image difference of at most 1 level on average. Their midroute hand paths must differ by more than 15 mm on average. Full-panel scores remain available even if a pair misses that rule.
