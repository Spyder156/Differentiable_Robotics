# Exploratory transfer from a frame-local encoder to native motor control

Separate studies measured the information and temporal behavior of a relation-trained frame encoder. Those held-out readouts were available before this integration test. This follow-up asks whether its learned features improve closed-loop robot actions when used alongside the common smoothed-DINO controller. A PCA representation fitted without relation supervision is the reference channel.

Use one training seed (11), two frozen additional visual representations (relation and PCA) and two separately trained clock families (geometry and free) for a four-arm comparison. Each arm has four planner launches per complete 40-tick block and uses its original validation-derived threshold. Causal image features come from the same current unsmoothed DINO observation. Test the sixteen newly registered starts 7 and 24 for tasks 0 and 4 of each native suite on D. No performance at these starts selects an encoder, token, clock, or threshold.

The primary within-family contrasts are relation minus PCA, once for the geometric gate and once for the free gate. Also report the difference between geometric and free gating within each encoder. Run the full four-arm, single-device cohort only if higher-priority native studies permit it. Partial cohort counts must remain separate from the complete arm comparison.
