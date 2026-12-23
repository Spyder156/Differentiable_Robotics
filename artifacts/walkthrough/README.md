# Motion tokens walkthrough

The offline edition is a single file, `walkthrough/motion-tokens-explained.html`, under the project HDD root. Open it directly in a browser. Playback controls, command forecasts, captured images, and rotatable trajectories are embedded. External links in the sources section are optional.

## Rebuild

Run `OPENBLAS_NUM_THREADS=1 python3 artifacts/walkthrough/build.py /media/raghav/HardDrive1/ActionTokenisation` with NumPy, Pillow, PyArrow and Matplotlib. The script reads the existing recordings, LIBERO subset, encoder features, grasp pairs and one-cut evaluation archive from that root.

The extra files in `walkthrough/inputs` are the four `intent_{normal,zero,fresh,blend}_spatial_t0_ep0.npz` previews from the pod's `/workspace/aktok/sim_eval`, episode 0 from `encoder_v1c/features_all` saved as `inertia_v1c_ep0.npz`, and `forecasts.json`. To regenerate the latter, run `export_forecasts.py OUTPUT.json` with `USE_LANG=1 TASK_EMB=0` on the prepared pod with both the encoder training directory and the trained overlap head module on PYTHONPATH. Keep recordings, intermediate inputs and the media-bearing edition on the HDD.

The build embeds four paper figures in the HTML and writes standalone PNGs under `walkthrough/figures` on the HDD. The architecture diagram is also available as a vector PDF. Frozen and smoothed DINO share a PCA basis in the comparison plate. The local turn diagram uses the full feature vectors.
