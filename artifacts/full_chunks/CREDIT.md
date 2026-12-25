# Prospective follow-up on credit assignment

A held-out demonstration analysis of the smooth-DINO controller showed lower action imitation error for a mixer trained only through its predicted destinations and feedback actions than for the geometry policy that also received policy-gradient and comparative boundary supervision. That observation motivated this separately registered native experiment. The demonstration result was available when this design was selected.

Use seed 11 and sixteen new physical starts. Each of spatial, object, goal and LIBERO-10 contributes tasks 0 and 4 at native initializations 12 and 37. Evaluate all four conditions on the same GPU for each starting state. Select no further weights, thresholds or initializations using the native outcomes. Every complete 40-action block must contain exactly four planner launches. Early success can shorten the final block.

- Fully credited geometric policy from the primary study, using matched-quota deployment.
- Geometric policy trained from the same initialization and demonstration collection without the explicit boundary-credit objective. It still learns through predicted destinations and motor actions. Deploy its turns at the same quota.
- Separately fitted fixed-ten policy from the primary experiment, using its regular ten-action clock.
- Fully credited geometric weights with a causal analytic clock driven only by the previous applied gripper command. The same quota and geometric weights isolate the timing intervention.

Compare credited versus credit-suppressed geometry, credited geometry versus the same-weight analytic clock, and credit-suppressed geometry versus the separately trained fixed-ten policy. Report native counts and within-task paired intervals for the named trials, along with the per-task table and actual planner usage. The eight-task, single-seed design evaluates transfer of the demonstration observation into closed-loop control.
