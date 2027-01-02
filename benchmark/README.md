# LIBERO policy benchmark

Development is focused on our motion-based robotics policy. Its learned representation, temporal mixer, adaptive chunks and whole-episode credit belong to that policy.

The paper compares our policy with two ordinary baselines.

| Policy | Standard training | Evaluation |
| --- | --- | --- |
| ACT | Native action imitation and latent KL objective | Whole-task LIBERO success at three training checkpoints |
| π0.5 | Native flow-matching objective | Whole-task LIBERO success at three training checkpoints |

Use the registered demonstrations, official starts and simulator task predicates. Report demonstration exposure, additional robot experience and compute per policy. Evaluate our policy on the same starts when its training configuration is agreed.

The [archived three-arm study](archived_three_arm_study.md) records the earlier modified-policy experiments. Their raw trajectories and results remain available for provenance.

To rebuild the offline comparison from rollout receipts, run `python3 -m benchmark.reader /media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1`.
