# One recorded action per simulator control

The public parquet files assign adjacent samples timestamps 0.1 seconds apart. The native simulator runs at 20 Hz. We checked the underlying physical sampling before changing the model's timing convention.

The lexicographically first public original HDF5 file in each familiar LIBERO suite was selected before inspecting any matching results. We matched six-axis commands by rounded value, discarded values repeated across raw demonstrations, and required at least 60% of the parquet episode and at least 20 unambiguous matches to the same raw trajectory. All three raw environments declare a 20 Hz controller.

Across 132 matched demonstrations, 17,061 of 17,065 comparable adjacent parquet rows advanced exactly one raw simulation control. Three advanced two controls and one advanced four. For these recordings, each model tick should represent one native control. The raw HDF5 comparison covers three familiar tasks. All 40 tasks were not audited.

The public parquet revision is `a4336d589d589045d1c56423ffdf3b88a0e19b1f`. The original HDF5 revision is `f13aa24a3da8c43c7225569f28c562979fa0e35a`. Per-episode alignments are stored on the research HDD under `fair_motion/flow/source_clock_receipt.json`. [Reproduce the alignment](../../sim/fair_motion_flow/source_clock.py).

