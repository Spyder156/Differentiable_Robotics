"""Export both camera arms through the original source-only regional projection."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pixel_protocol import digest, seal


def cells(h):
    return h[:, :256], h[:, 256:].reshape(len(h), 16, 128)


def projection(embeddings, lookup, rows):
    stats = {}
    for row in rows[::4]:
        episode = lookup[row["id"]]
        start = episode["start"]
        for k, m in enumerate(cells(embeddings[start:start + episode["T"]:24]), 2):
            x = m.reshape(-1, m.shape[-1]).astype("d")
            if k not in stats:
                stats[k] = [x.sum(0), x.T @ x, len(x)]
            else:
                stats[k][0] += x.sum(0)
                stats[k][1] += x.T @ x
                stats[k][2] += len(x)
    out = {}
    for k, (total, gram, n) in stats.items():
        mu = total / n
        values, vectors = np.linalg.eigh(gram / n - np.outer(mu, mu))
        keep = np.arange(len(values) - 1, len(values) - 33, -1)
        out[f"mu{k}"] = mu.astype("f")
        out[f"basis{k}"] = (vectors[:, keep] / np.sqrt(values[keep].clip(.001))).astype("f")
    return out


def project(h, p):
    blocks = []
    for k, block in enumerate(cells(h), 2):
        z = (block.astype("f") - p[f"mu{k}"]) @ p[f"basis{k}"]
        blocks.append(z.reshape(len(h), -1, 32).astype("e"))
    return np.concatenate(blocks, 1)


@torch.inference_mode()
def export(root, arm):
    from grasp_state import Features
    source = Path("/workspace/aktok")
    frames = source / "frames224"
    lookup = {e["ep"]: e for e in json.loads((frames / "index.json").read_text())}
    base = root / arm
    data = base / "data"
    for d in (root / "cache", data / "episodes", base / "models", base / "locks", base / "native", base / "logs"):
        d.mkdir(exist_ok=True, parents=True)
    if not (base / "inputs").exists():
        (base / "inputs").symlink_to(root / "inputs", target_is_directory=True)
    weights = root / "weights" / (arm + ".pt")
    table = root / "inputs/design.json"
    splits = json.loads(table.read_text())["splits"]
    shutil.copyfile(table, data / "design.json")
    img = np.load(frames / "all_img.npy", mmap_mode="r")
    state = np.load(frames / "all_state.npy", mmap_mode="r")
    cache = root / "cache" / (arm + ".npy")
    if not cache.exists():
        net = Features(weights, root / "inputs/dinov2_base_config.json").eval().cuda()
        mu = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
        sd = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
        tmp = cache.with_suffix(".part")
        h = np.lib.format.open_memmap(tmp, mode="w+", shape=(len(img), 2304), dtype=np.float16)
        for t in range(0, len(img), 64):
            batch = torch.from_numpy(img[t:t+64].copy()).permute(0,3,1,2).contiguous().cuda().float() / 255
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h[t:t+len(batch)] = net((batch-mu)/sd).half().cpu().numpy()
            if t % 32768 == 0:
                print(arm, "embedded", t, "/", len(img), flush=True)
        h.flush()
        del h, net
        tmp.replace(cache)
    features = np.load(cache, mmap_mode="r")
    p = projection(features, lookup, splits["train"])
    np.savez(data / "projections.npz", **p)
    for split, rows in splits.items():
        for row in rows:
            e = lookup[row["id"]]
            assert e["task"] == row["task"]
            ticks = slice(e["start"], e["start"] + e["T"])
            with np.load(source/"encoder_v1c/features_all"/row["file"]) as f:
                q, a = f["state"], f["actions"]
                assert np.array_equal(q, state[ticks]) and a.shape == (e["T"], 7)
            v = project(features[ticks], p)
            assert np.isfinite(v).all()
            np.savez(data/"episodes"/row["file"], inertia=v, q=q.astype("f"), a=a.astype("f"))
        print(arm, "projected", split, len(rows), flush=True)
    with np.load(root/"inputs/sensor_pairs.npz") as f:
        ids, rgb = f["episode_tick"], f["rgb"]
    ticks = [lookup[int(i)]["start"] + int(t) for i,t in ids]
    assert np.array_equal(rgb, img[ticks])
    np.savez(base/"sensor_pairs.npz", rgb=rgb, episode_tick=ids, v1c=project(features[ticks], p))
    seal(base/"export.json", dict(arm=arm, weights=digest(weights), projections=digest(data/"projections.npz"),
         design=digest(table), source_rgb_reference=digest(root/"inputs/sensor_pairs.npz"), frames=len(img),
         output_reference=digest(base/"sensor_pairs.npz"), splits={s:len(r) for s,r in splits.items()}))


if __name__ == "__main__":
    root, arm = Path(sys.argv[1]), sys.argv[2]
    sys.path.insert(0, str(root/"inputs"))
    torch.set_float32_matmul_precision("highest")
    with threadpool_limits(limits=3):
        export(root, arm)

