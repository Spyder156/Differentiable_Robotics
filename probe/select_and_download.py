"""Stage 0a probe: select 100 LIBERO episodes stratified across the 40 tasks and download their parquet files.

Dataset: physical-intelligence/libero (LeRobot v2.0). One parquet per episode at
data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet, chunk = episode_index // 1000.
Images are stored inside the parquet as PNG bytes (no video files).
Output: /media/raghav/HardDrive1/ActionTokenisation/data/libero_subset/ (HDD), plus selection.json.
"""
import json, os, sys, time
from huggingface_hub import hf_hub_download

REPO = "physical-intelligence/libero"
OUT = "/media/raghav/HardDrive1/ActionTokenisation/data/libero_subset"
N_PER_TASK = 100 // 40  # 2 per task = 80
EXTRA = 100 - 40 * N_PER_TASK  # 20 more, taken from the longest-horizon tasks (LIBERO-10 are task_index 0..9)

os.makedirs(OUT, exist_ok=True)
meta_dir = os.path.join(OUT, "meta"); os.makedirs(meta_dir, exist_ok=True)
for f in ["meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl", "meta/stats.json"]:
    try:
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=OUT)
        print("meta", p)
    except Exception as ex:
        print("meta skip", f, ex)

tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(OUT, "meta/tasks.jsonl"))}
episodes = [json.loads(l) for l in open(os.path.join(OUT, "meta/episodes.jsonl"))]
task_of = {t: i for i, t in tasks.items()}
by_task = {}
for e in episodes:
    ti = task_of[e["tasks"][0]]
    by_task.setdefault(ti, []).append(e)
print("episodes", len(episodes), "tasks", len(by_task))

# stratified pick: evenly spaced episodes within each task (deterministic)
sel = []
for ti in sorted(by_task):
    eps = by_task[ti]
    k = N_PER_TASK
    idx = [int(round(j * (len(eps) - 1) / max(k - 1, 1))) for j in range(k)] if k > 1 else [len(eps) // 2]
    for j in idx:
        sel.append((ti, eps[j]["episode_index"], eps[j]["length"]))
# extras from LIBERO-10 tasks (0..9): two more each
for ti in range(10):
    eps = by_task[ti]
    chosen = {e for (t, e, _) in sel if t == ti}
    cand = [e for e in eps if e["episode_index"] not in chosen]
    for j in [len(cand) // 3, 2 * len(cand) // 3]:
        if len(sel) < 100 and cand:
            e = cand[min(j, len(cand) - 1)]
            sel.append((ti, e["episode_index"], e["length"]))
sel = sorted(set(sel))
print("selected", len(sel), "episodes, total frames", sum(l for _, _, l in sel))
json.dump([{"task_index": t, "task": tasks[t], "episode_index": e, "length": l} for t, e, l in sel],
          open(os.path.join(OUT, "selection.json"), "w"), indent=1)

t0 = time.time()
for n, (ti, ei, L) in enumerate(sel):
    rel = f"data/chunk-{ei // 1000:03d}/episode_{ei:06d}.parquet"
    for attempt in range(3):
        try:
            hf_hub_download(REPO, rel, repo_type="dataset", local_dir=OUT)
            break
        except Exception as ex:
            print("retry", rel, ex); time.sleep(5)
    print(f"[{n+1}/{len(sel)}] {rel} task {ti} len {L}  {time.time()-t0:.0f}s", flush=True)
print("DONE")
