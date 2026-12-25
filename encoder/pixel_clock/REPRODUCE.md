# Reproducing the pixel–motor study

The portable results packet opens by double-clicking `display/index.html`. The raw-data archive, trained weights and numeric outputs are under `full_chunks_dec25/pixel_clock` on the research HDD. `results/deployment.json` is the authoritative singleton score table. It records a separate live-scheduler decision check. `results/report.json` records the initial batched approximation and the independent motor-loss gradient audit. `results/channels.json` and `results/placement_diagnostic.json` are labeled post-fit diagnostics.

Use the original FoundationScale protocol with its 2,174 window archives and five-way teacher costs. Image preparation requires the original LIBERO parquet and matched multichunk episode cache. The teacher costs can be packed on the data host and transferred to the compute host independently of the videos. The experiment uses PyTorch, NumPy, Pillow and PyArrow on the GPU host. Building the figures additionally uses matplotlib.

```bash
# SCALE contains protocol.json, windows/ and costs/. PROJECT holds data/ and multichunk/cache/.
# STUDY is the chosen research volume. CODE points to this directory in the repository.
mkdir -p "$STUDY/code"
rsync -rt --exclude=__pycache__ "$CODE/" "$STUDY/code/"
python "$STUDY/code/pack_costs.py" "$SCALE" "$STUDY"
python "$STUDY/code/prepare.py" "$PROJECT" "$SCALE" "$STUDY"
python "$STUDY/code/train.py" "$STUDY"
python "$STUDY/code/evaluate.py" "$STUDY"
python "$STUDY/code/deployment_audit.py" "$STUDY"
python "$STUDY/code/latent_evidence.py" "$STUDY"
python "$STUDY/code/channel_audit.py" "$STUDY"
python "$STUDY/code/placement_diagnostic.py" "$STUDY"
python "$STUDY/code/evidence.py" "$STUDY" --foundation-scale "$SCALE"
```

The native simulator imports `pixel_clock_model.load_heads(study)`, uses `Scheduler(mode, bank.get(mode, []))`, calls `observe_image` with the current recorded exterior RGB and then `tick(t, z, q, previous_action)` before executing the next control. The official motor supplies a ten-action diffusion plan at every registered query. Use `models/L8/native_lock.json` to verify the prespecified full-scale seed-11 deployment. The separate `models/lock.json` verifies all 36 offline checkpoints. The architecture, source-only selection and native experiment scope are in `DESIGN.md`.
