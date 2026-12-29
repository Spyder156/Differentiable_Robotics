# Two-camera motion-based action timing in LIBERO

This experiment asks whether a robot should use the local turn of a **plan-conditioned visual representation** to choose its next motor proposal. It compares a regular ten-control interval, a learned direct score and a directed turn score under a shared limit of two motor queries per complete 20 controls.

## What physically ran

Each native controller reads the current rotated exterior and wrist images, 8 measured hand and jaw coordinates, the last 7 applied motor commands and the instruction. A frozen ordered visual encoder maps each view to 17 regional 32-dimensional features. The motor uses recent available observations. The timing head receives its actual outstanding 20-command proposal. A positive score launches a fresh action decoder in the simulator. Every applied command is independently checked against the recorded proposal and its age.

The source demonstrations contain 30 short-suite instructions, with 1,183 training and 131 validation episodes. The 10 long-suite instructions supply withheld physical tasks. The initial suite at layout index 12 includes all 40 tasks. Historical camera training and previous work on the benchmark make this a prospective policy run on reused benchmark environments. The source archive was recorded at 10 Hz and native control runs at 20 Hz. Training and the main controllers use relative ticks. The 20-control window is one native second.

## Experiments

- The three cold-fitted seed-11 policies are directly compared at 1,800 updates and at 18,000 updates. The fixed/direct/turn comparison also changes the downstream motor weights through joint training.
- A timing-only intervention keeps the source-fitted turn or direct motor intact and forces its true second decoder call at phase ten.
- A transfer intervention retains the previously validated capable two-camera ACT. Three new timing policies read the real proposal that this actor issued. At each selected instant the existing ACT decodes the new queue once.
- Native-return interventions preserve a fixed actor and fit its surface/readout using real source branches. The separate selected-weight and 100-update arms have their own source receipt. Their registered physical outcomes are stored apart from the imitation comparisons.

Within each complete 20-control window the first decoder call occurs at phase zero. The second can occur once at phases 5 through 15. For the directed score, the actor takes the difference between two unit secant directions of the 96-dimensional task- and plan-conditioned path, at ticks t−4, t−2 and t. A learned orientation conditioned on the queued plan and earlier two points scores that direction change. Incomplete final windows have their actual calls counted.

## Evidence

The HDD study directory is `matched_dual_native/`. Open `viewer/index.html` for synchronized native footage, physical task completion and selected queue boundaries. `native_results.json` contains all arms, return flags, acquisitions, actual caller counts and task-clustered paired comparisons. `lineage_audit.json` identifies any input or action difference before distinct query times under identical motors. `event_alignment.json` measures temporal proximity to named grasps with a same-episode duration-distribution control.

Each `trials/<tag>/<case>.npz` contains full native action queues, per-tick visual/regional vectors, both camera hashes and keyframes, 96-dimensional temporal states, proprioception, physical start/end fingerprints and the actual goal predicate flags. `compact_complete.json`, `mature_complete.json` and eligible secondary receipts rehash the complete corresponding archives. `native_verified.json` records final completeness and the exact files present at closure.

`geometry/turn_11/native_turns.png` shows three prespecified physical episodes. The 3D projection uses the episode only to draw the chart. `fp32_replay.json` reruns the frozen actor on the original GPU from each reached historical observation and held queue. The 96D clock itself uses full space. Group-level associations between the photographed turns and physical outcomes are exploratory.
