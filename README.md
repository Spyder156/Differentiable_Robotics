# Differentiable Robotics: motion tokens from a time-differentiable image embedding

This project asks whether a robot can learn a smooth visual representation whose changes in direction identify when it is worth choosing a new action plan. The original tokenizer encodes third-person video, represents a segment by its displacement in embedding space, and decodes actions from the current state and the remaining displacement.

The December 25 study includes a one-page [internal proposal](/media/raghav/HardDrive1/ActionTokenisation/full_chunks_dec25/paper/internal-proposal.pdf), a [scientific manuscript](/media/raghav/HardDrive1/ActionTokenisation/full_chunks_dec25/paper/manuscript.pdf), and a [local interactive evidence brief](/media/raghav/HardDrive1/ActionTokenisation/full_chunks_dec25/paper/index.html). On the research workstation, open the HTML directly in a browser. To read the report on another computer, extract the [offline research packet](/media/raghav/HardDrive1/ActionTokenisation/full_chunks_dec25/paper/research-packet.zip) and open `index.html`. See [paper and reproducibility sources](paper/) for the study design.

The grasp experiments add measured gripper and arm state, the previous command and the instruction before temporal mixing. Paired physics rollouts teach the mixer which decisions change final placement success. The [grasp study](artifacts/grasp_branch/FINDINGS.md) covers the single-mug recovery task, a two-instruction matched-grasp task, and the free-timing evaluation. On the work machine, open the [interactive report](</media/raghav/HardDrive1/ActionTokenisation/grasp_branch/index.html>) to inspect the physical rollouts and latent trajectories.

Layout
- `METHOD_v0.md`, `METHOD_v0.1_patch.md`: method write-up and corrections.
- `probe/`: stage-0 probes on frozen encoders (turning angle, pause floor, pixel-shift ratio), surface probes, encoder sensitivity test.
- `encoder/`: Inertia encoder (train, eval, verify, export), chunkers (`chunk_turns.py`, `chunk_coherence.py`), tokeniser pipelines v1 to v4, Rerun visualisers, RunPod runner scripts.
- `encoder/results/`, `probe/results/`: metrics, figures and Rerun recordings (`.rrd`, open with `rerun <file>`).
- `OVERNIGHT_REPORT.md`: results and honest status.
- `artifacts/motion_tokens.html`: the method note with animated figures.

Compute runs on RunPod pods; the pod scripts expect the data under `/workspace/aktok`.
