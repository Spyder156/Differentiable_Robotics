# Working on this PC and this project: the practical handbook

For a collaborator sitting down at Raghav's machine. Nothing here is about the research idea; it is how things are set up,
where things are, and the traps that have already cost hours.

## 1. The machine
- Linux, RTX 5070 Ti (16 GB, Blackwell sm_120, CUDA 12.8), 64 GB RAM. Local GPU is for quick tests only.
- Rule: training, data prep and evaluation run on RunPod, never on this PC. Everything heavier than a 2-second shape test goes to a pod.
- Conda env for local scripts: `/home/raghav/miniconda3/envs/vision/bin/python` (numpy, torch, scipy, sklearn, rerun-sdk 0.47, matplotlib, PIL).
- Project directory: `/home/raghav/workspace/research-vault-projects/Action-Tokenisation` (git, pushed to `github.com/Spyder156/Differentiable_Robotics`, branch `main`).
- Big data on the HDD, never the SSD: `/media/raghav/HardDrive1/ActionTokenisation/` (checkpoints, recordings, feature exports, `runpod_ledger.log`).
- `repos/` inside the project holds clones of openpi and hnet; ignored by git.

## 2. RunPod: how we use it
- Pods are created through the GraphQL API with a helper: `probe/rp.sh '<graphql document>'`. It loads the API key from a Mecka env file inside the same shell and never prints it. Do not print, echo or copy that key anywhere.
- Create a pod (example used all week):
  ```
  KEY=$(cat ~/.runpod/ssh/runpodctl-ssh-key.pub)
  bash probe/rp.sh "mutation { podFindAndDeployOnDemand(input:{cloudType:SECURE, gpuCount:1, volumeInGb:0, containerDiskInGb:150, minVcpuCount:16, minMemoryInGb:48, gpuTypeId:\"NVIDIA GeForce RTX 4090\", name:\"raghav-aktok-<purpose>-<n>-<date>\", imageName:\"runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404\", ports:\"22/tcp\", volumeMountPath:\"/workspace\", env:[{key:\"PUBLIC_KEY\", value:\"$KEY\"}]}) { id costPerHr } }"
  ```
  Container disk only, no network volumes. GPU ids that worked: `NVIDIA GeForce RTX 4090` (0.89 $/h), `NVIDIA H100 80GB HBM3` (4.39 $/h), data centre EU-RO-1.
- Find the SSH address: `bash probe/rp.sh 'query { pod(input:{podId:"<id>"}) { runtime { ports { ip isIpPublic privatePort publicPort } } } }'` and take the public port mapped to 22.
- Connect: `ssh -i ~/.runpod/ssh/runpodctl-ssh-key -p <port> root@<ip>`. Use `ssh -n` inside loops and scripts.
- Terminate: `bash probe/rp.sh 'mutation { podTerminate(input:{podId:"<id>"}) }'`, then re-query to confirm `pod: null`.
- Every create and terminate goes into `/media/raghav/HardDrive1/ActionTokenisation/runpod_ledger.log` with a timestamp. Delete only pods you created; other people's pods are on the same account.
- `runpodctl` and the RunPod MCP account are not usable for this project (different account, no funds). Use `rp.sh`.
- Pod `irm18g4r43vnmm` (4090) is the long-running work pod: it holds the prepared data under `/workspace/aktok` and the simulator under `/workspace/sim`. Rebuilding it from scratch takes about 1.5 h (dataset download, frame decoding, feature export, simulator venv).

## 3. Layout on the pod
- `/workspace/aktok/frames224/`: all 273k LIBERO frames decoded to 224×224 as one memmap (`all_img.npy`, 77 GB) plus `index.json` (episode → start, length, task) and `all_state.npy`.
- `/workspace/aktok/frozen_feats/`: frozen DINOv2-B features per episode (`cls` 768-d, `grid` 16×768), 6.7 GB.
- `/workspace/aktok/data/libero_full/`: the raw parquet dataset (main and wrist camera as PNG bytes, state, actions).
- `/workspace/aktok/tasks.json`, `text_clip.npz`: task sentences and their CLIP token embeddings.
- `/workspace/aktok/tokenizer5/<run>/`, `tokenizer6/<run>/`: trained runs (`model.pt`, `policy.pt`, `norm.npz`, `log.json`).
- `/workspace/aktok/sim_eval/`: closed-loop results (`<tag>.json`, `<tag>.log`, recordings under `fullrec_<tag>/`).
- `/workspace/encoder/`, `/workspace/sim/`: the code, synced from the local `encoder/` and `sim/` with rsync.
- `/workspace/sim/venv/`: Python 3.8 venv with LIBERO, robosuite 1.4.1, MuJoCo 3.2.3 (the simulator). The policy side runs in the pod's default Python 3.12 with torch 2.8.

## 4. How a job is run
- Sync code: `rsync -az -e "ssh -i ~/.runpod/ssh/runpodctl-ssh-key -p <port>" encoder/<file>.py root@<ip>:/workspace/encoder/`.
- Launch detached, always: `(setsid nohup env VAR=... python3 script.py > /workspace/aktok/<name>.log 2>&1 < /dev/null &)`. A job started without this dies when the ssh session drops.
- Chains of runs are shell scripts (`encoder/pod_*.sh`) launched the same way; they print `=== name ===` before each run and a `DONE ...` marker at the end.
- Watching a job: a local script that sshes every few minutes and greps the log (see the `poll_*.sh` pattern). Foreground `sleep` in the assistant's tool is blocked; background pollers are the way.
- Fetching results: rsync the json/log files into `encoder/results/` or `sim/results/`, then commit. Small commits, one per piece of work, plain messages, no tool attribution lines.

## 5. The simulator harness
- `sim/sim_server.py` runs inside the py3.8 venv and talks to the policy process over TCP with pickle (`sim/sim_client.py` starts it). Actions must be sent as plain lists (the server's numpy 1.22 cannot unpickle numpy-2 arrays).
- Frames: rendered at 256, rotated 180° (`[::-1, ::-1]`) to match the dataset orientation, then resized to 224 with PIL bicubic for the encoder. Both cameras are returned.
- Each policy process starts its own server on its own port; several evaluations run in parallel on one pod (4 to 6 are fine on the 4090).
- EGL rendering works on the 4090 pod. On the H100 the servers died silently under GPU load; `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` is the fallback (slow, 330 ms per step).
- The dataset's task order differs from the simulator's within a suite: map by the task sentence (`tasks.json`), never by index. Demo j does not correspond to init state j.
- Plumbing checks exist and should be re-run after any change to rendering or features: `sim/check_frames.py`, `check_features.py`, `check_replay.py`, `check_state.py`.

## 6. pi0.5 (LeRobot port), if you need it again
- `pip install "lerobot[pi,libero]"`, then torch 2.9.1 / torchvision 0.24.1 / torchaudio 2.9.1 from the cu128 index; wrap the `praxis` import in `lerobot/policies/__init__.py` in try/except (needs a newer torch.compile).
- The PaliGemma tokenizer on the Hub is gated; the `unsloth/gemma-2b` tokenizer reproduces its ids exactly (verified against Google's public sentencepiece file); patch the checkpoint's cached `policy_preprocessor.json` to point at a local save of it.
- Use `lerobot/pi05_libero_finetuned` (ships normalisation statistics). `lerobot/pi05_libero` ships none and drifts to 0% in closed loop.
- LeRobot's own LIBERO environment aborts in the renderer after ~50 steps; drive pi0.5 through our harness (`sim/pi05_eval.py`).
- Scripts: `sim/pi05_eval.py`, `pi05_features.py`, `pi05_head_train.py`, `pi05_hybrid_eval.py`, `pi05_seq_*.py`. Setup notes: `/home/raghav/.claude/projects/.../memory/pi05-lerobot-setup.md`.

## 7. Rerun
- Local viewer: `rerun <file.rrd>` (0.47). Recordings are built from npz dumps with `sim/rerun_hybrid.py` (hybrid episodes) and `sim/rerun_episode.py` (our stack, all stages). One episode per file; the view title carries success, step count and task.
- Paths in 3D views use one scale for all axes; per-axis scaling distorts shapes and was a bug once.

## 8. Traps that already cost time
- `pkill -f <pattern>` or `pgrep -f <pattern>` over ssh matches the ssh shell's own command line and kills the session (exit 255). Anchor the pattern (`^python3 script.py`) or break the literal with a character class (`OUT_TAG=pi05_spatia[l]`).
- Editing a line with sed/replace and appending a `# comment` swallows the rest of that line. Three definitions were lost that way in one evening. After any such edit, grep that every setting the script reads is still defined.
- A numpy-2 array pickled to a numpy-1 process fails with `No module named numpy._core`.
- `torch.load` of checkpoints containing numpy arrays needs `weights_only=False` on torch ≥ 2.6.
- The dataset metadata says 10 fps, but one frame is one 20 Hz simulator step (demo actions replay 1:1).
- Polling for a "DONE" string must count exact markers; per-run and chain-level markers must differ.
- Do not run anything from the GitHub `.github/modernize` folder; it is a stray tool runtime and is git-ignored.

## 9. Where the write-ups are
- `OVERNIGHT_REPORT.md`: chronological results and dead ends, kept honest.
- `artifacts/motion_tokens.html`: the method-and-results note (also published as a private Claude artifact).
- `encoder/results/`, `sim/results/`: every number in the reports, as json and logs.
- The assistant's memory directory (`~/.claude/projects/-home-raghav-workspace-research-vault-projects-Action-Tokenisation/memory/`) has short notes per topic; they are notes, not instructions.
