"""Plumbing: feed pi0.5 a demo frame from the dataset it was fine-tuned on and compare its predicted chunk with the demo's next
actions (sign, scale, gripper convention). If these match, the policy side is right and any closed-loop failure is in the loop."""
import os, io, glob, json, numpy as np, torch, pyarrow.parquet as pq
from PIL import Image
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors
POL = "lerobot/pi05_libero"; dev = torch.device("cuda"); policy = PI05Policy.from_pretrained(POL).to(dev).eval(); pre, post = make_pre_post_processors(policy.config, POL, preprocessor_overrides={"device_processor": {"device": str(dev)}})
tasks = {int(k): v for k, v in json.load(open("/workspace/aktok/tasks.json")).items()}
files = sorted(glob.glob("/workspace/data/libero_full/data/*/episode_*.parquet"))
def to_t(img): return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)[None]
for f in [files[1261], files[829], files[379]]:
    d = pq.read_table(f).to_pandas(); task = int(d["task_index"].iloc[0]); row = d.iloc[20]
    img = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")); wr = np.asarray(Image.open(io.BytesIO(row["wrist_image"]["bytes"])).convert("RGB"))
    batch = {"observation.images.image": to_t(img), "observation.images.image2": to_t(wr), "observation.state": torch.tensor(np.asarray(row["state"], np.float32))[None], "task": [tasks[task]]}
    policy.reset()
    with torch.inference_mode(): chunk = post(policy.predict_action_chunk(pre(batch)))[0].float().cpu().numpy()
    gt = np.stack([np.asarray(d["actions"].iloc[20 + i], np.float32) for i in range(10)])
    print(f"task {task} '{tasks[task][:40]}' frame 20: img {img.shape} state {np.round(np.asarray(row['state'])[:3],3)}")
    print("   pred first 3 actions:", np.round(chunk[:3], 2).tolist()); print("   demo first 3 actions:", np.round(gt[:3], 2).tolist())
    print(f"   L1 pred vs demo over 10 steps {np.abs(chunk[:10] - gt).mean():.3f}; gripper pred {np.round(chunk[:10, 6], 2).tolist()} demo {gt[:10, 6].tolist()}", flush=True)
print("DONE check actions")
