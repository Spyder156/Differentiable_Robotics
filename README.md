# Differentiable Robotics: motion tokens from a time-differentiable image embedding

Robot policies encode frames with image encoders whose output is not differentiable in time, and predict actions in
fixed-length chunks. This project trains an encoder whose embedding path is smooth and proportional to the motion
(Inertia), cuts the path where the motion changes, uses each piece as a token (a displacement on the manifold), and
decodes actions from the current embedding and the remaining displacement. Data: LIBERO, third-person camera only.

Layout
- `METHOD_v0.md`, `METHOD_v0.1_patch.md`: method write-up and corrections.
- `probe/`: stage-0 probes on frozen encoders (turning angle, pause floor, pixel-shift ratio), surface probes, encoder sensitivity test.
- `encoder/`: Inertia encoder (train, eval, verify, export), chunkers (`chunk_turns.py`, `chunk_coherence.py`), tokeniser pipelines v1 to v4, Rerun visualisers, RunPod runner scripts.
- `encoder/results/`, `probe/results/`: metrics, figures and Rerun recordings (`.rrd`, open with `rerun <file>`).
- `OVERNIGHT_REPORT.md`: results and honest status.
- `artifacts/motion_tokens.html`: the method note with animated figures.

Compute runs on RunPod pods; the pod scripts expect the data under `/workspace/aktok`.
