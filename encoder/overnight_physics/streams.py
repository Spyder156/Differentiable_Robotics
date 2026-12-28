"""Original exterior camera, source projection, timestamp alignment and physical observation cache."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def write(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False))
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wait(path):
    while not path.exists():
        time.sleep(4)


def shift(frame, key):
    i = hashlib.sha256(key.encode()).digest()[0] % 4
    dy, dx = ((0,-1),(0,1),(1,0),(-1,0))[i]
    y = (np.arange(frame.shape[0])-dy).clip(0, frame.shape[0]-1)
    x = (np.arange(frame.shape[1])-dx).clip(0, frame.shape[1]-1)
    return frame[y[:,None], x[None,:]]


class FrameReader:
    def __init__(self, root, precision="fp32"):
        self.root = Path(root)
        core = self.root / "core"
        sys.path.insert(0, str(core))
        from grasp_state import Features
        self.net = Features(core/"encoder_v1c_step6000.pt", core/"dinov2_base_config.json").cuda().eval()
        self.precision = precision
        self.proj = {k:torch.tensor(v,device="cuda") for k,v in np.load(core/"projections.npz").items()}
        self.mean = torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
        self.sd = torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]

    def cells(self, full):
        p = self.proj
        scene = (full[...,:256]-p["mu2"])@p["basis2"]
        patches = (full[...,256:].reshape(*full.shape[:-1],16,128)-p["mu3"])@p["basis3"]
        return torch.cat([scene.unsqueeze(-2), patches], -2)

    @torch.inference_mode()
    def __call__(self, rgb, batch=16):
        from PIL import Image
        a = np.asarray(rgb)
        single = a.ndim == 3
        if single:
            a = a[None]
        if tuple(a.shape[-3:-1]) != (224,224):
            a = np.stack([np.asarray(Image.fromarray(im).resize((224,224), Image.Resampling.BICUBIC)) for im in a])
        results = []
        for k in range(0,len(a),batch):
            v = torch.tensor(a[k:k+batch],device="cuda").permute(0,3,1,2).float()/255
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.precision=="bf16"):
                full = self.net((v-self.mean)/self.sd)
            results.append(self.cells(full.float()).half().cpu().numpy())
        z = np.concatenate(results)
        return z[0] if single else z


def roster(root):
    prev = json.loads((root/"core/previous_split.json").read_text())
    tags = {r["key"]:r for r in prev["native"]}
    rows = []
    for d in ("counterfactual","precision_physical"):
        group = json.loads((root/d/"protocol.json").read_text())["rows"]
        for item in group:
            tag = tags.get(item["key"])
            if tag is not None:
                rows.append(dict(item, part=tag["part"], group=tag["native_transfer_group"], folder=d, source_sha=tag["source_sha"]))
    assert len(rows) == 340
    return rows


def cache_forks(root):
    wait(root/"physics.ready")
    out = root/"forks"
    out.mkdir(exist_ok=True)
    reader = FrameReader(root)
    rows = roster(root)
    receipts = []
    for idx, r in enumerate(rows):
        source = root/r["folder"]/"scenes"/(r["key"]+".npz")
        dest = out/(r["key"]+".npz")
        if dest.exists():
            receipts.append(dict(key=r["key"], sha=digest(dest)))
            continue
        assert digest(source) == r["source_sha"]
        with np.load(source) as raw:
            hist = raw["history"]
            rgb = raw["rgb"]
            horizon = np.array([4,8] if rgb.shape[1]==2 else list(range(1,9)),dtype=np.int16)
            raw_images = np.concatenate([hist,rgb.reshape(-1,224,224,3)])
            optical = np.stack([shift(im, r["key"]+"/opt/"+str(j if j<4 else (j-4)%len(horizon)+4)) for j,im in enumerate(raw_images)])
            cells = reader(np.concatenate([raw_images,optical])).reshape(2,len(raw_images),17,32)
            src = np.load(root/"source/compact/episodes"/r["donor"])
            u = np.concatenate([src["a"][:r["history_count"]], np.repeat(raw["actions"][:1],4,axis=0)])[-12:]
            if "history_actions" in raw:
                assert np.array_equal(u,raw["history_actions"])
            kw = dict(history=cells[:,:4], endpoints=cells[:,4:].reshape(2,7,len(horizon),17,32),
                      history_q=raw["history_q"],commands=raw["actions"],q=raw["q"],prefix_u=u,ticks=horizon,
                      fingerprint=raw["fork"] if "fork" in raw else raw["fork_fingerprint"])
            np.savez_compressed(dest,**kw)
        receipts.append(dict(key=r["key"], sha=digest(dest)))
        if idx%25==0:
            print("Physical cache",idx,flush=True)
    write(out/"lock.json",dict(precision="full FP32 v1c; source PCA coordinates stored FP16",source=rows,files=receipts,projection=digest(root/"core/projections.npz"),camera=digest(root/"core/encoder_v1c_step6000.pt")))


def cache_jitter(root):
    wait(root/"shards.ready")
    out = root/"optical"
    out.mkdir(exist_ok=True)
    reader=FrameReader(root)
    meta=[]
    for task in range(40):
        p=root/"shards"/f"task_{task}.npz"
        dest=out/f"task_{task}.npz"
        if not dest.exists():
            with np.load(p) as f:
                rgb=f["rgb"]; ix=f["index"]; allz=[]
                for i,frames in enumerate(rgb):
                    warped=np.stack([shift(im,f"night-camera-opt/{ix[i,2]}/{ix[i,3]-4+j}") for j,im in enumerate(frames)])
                    allz.append(reader(np.concatenate([frames,warped])).reshape(2,28,17,32))
                np.savez_compressed(dest,cells=np.array(allz),index=ix,q=f["q"],a=f["actions"],prev=f["prev"])
        meta.append(dict(task=task,source=digest(p),features=digest(dest)))
        if task%5==0:print("Optical cache",task,flush=True)
    write(out/"lock.json",dict(source=meta,precision="Original v1c FP32; features on identical clean/shifted RGB; per-native-tick shift"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["fork","jitter"]);args=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    (cache_forks if args.mode=="fork" else cache_jitter)(args.root)
