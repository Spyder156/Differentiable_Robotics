"""Frozen geometry_s11 lift audit. Embed on the pod, then score untouched objects."""
import argparse
import json
from pathlib import Path

import numpy as np

OFFSETS = (0, 4, 8, 12, 16, 20)
CONDITIONS = ("recorded", "shared_robot_state", "shared_vision")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def embed(paths, dest):
    import torch
    from native_anchor import AnchorAssets
    assets = AnchorAssets()
    from multichunk import Mixer
    mixer = Mixer().cuda().eval()
    weights = Path("/workspace/aktok/multichunk/models/geometry_s11.pt")
    mixer.load_state_dict(torch.load(weights, weights_only=True)["model"])
    dest.mkdir(exist_ok=True)
    with torch.inference_mode():
        for path in paths:
            output = dest / path.name
            if output.exists():
                continue
            with np.load(path) as pair:
                prefix, after = pair["prefix"], pair["after"]
                images = np.concatenate([prefix, *after])
                features = torch.cat([assets.vision_batch(images[i:i+16]) for i in range(0,len(images),16)])
                features = torch.stack([torch.cat([features[:len(prefix)], part])
                                        for part in features[len(prefix):].split(after.shape[1])])
                ema = features[:,0]
                smoothed = [ema]
                for x in features[:,1:].unbind(1):
                    ema = assets.alpha*x + (1-assets.alpha)*ema
                    smoothed.append(ema)
                x = (torch.stack(smoothed,dim=1)-assets.xmean)/assets.xstd
                task = assets.task_id(str(pair["language"]))
                z = assets.surface(x, torch.ones(x.shape[:2], device="cuda", dtype=torch.bool),
                                   assets.words[[task,task]], assets.wordmask[[task,task]])
                q = torch.from_numpy(pair["q"]).cuda()
                actions = torch.as_tensor(pair["actions"],device="cuda",dtype=torch.float32)
                prev = torch.cat([torch.zeros_like(actions[:1]),actions]).expand(2,-1,-1)
                result = {k:pair[k] for k in ("object_name","layout","lift_start","object_z","q")}
                for condition in CONDITIONS:
                    visual = z.mean(0,keepdim=True).expand_as(z) if condition=="shared_vision" else z
                    state = q.mean(0,keepdim=True).expand_as(q) if condition=="shared_robot_state" else q
                    h = mixer.sequence(visual,state,prev)[0].cpu().numpy()
                    if not np.allclose(h[0,:len(prefix)],h[1,:len(prefix)],atol=2e-5,rtol=0):
                        raise RuntimeError(f"prefix mismatch in {path}")
                    # The duplicated prefixes are numerically identical up to GPU rounding.
                    h[:, :len(prefix)] = h[0, :len(prefix)].copy()
                    result[condition] = h
                tmp = output.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,**result)
                tmp.replace(output)


def vectors(h, t):
    incoming = unit(h[:,t-4]-h[:,t-8])
    outgoing = unit(h[:,t]-h[:,t-4])
    bend = outgoing-incoming
    return dict(signed_turn=unit(bend), outgoing=outgoing, state=unit(h[:,t]),
                turn_size=np.linalg.norm(bend,axis=1,keepdims=True))


def score(rows, name):
    per_object = {}
    for obj in sorted({r[0] for r in rows}):
        held = [r for r in rows if r[0]==obj]
        calls, ranks = [], []
        for _, layout, query in held:
            sources = {}
            for other, init, features in rows:
                if obj != other and layout != init:
                    sources.setdefault(other,[]).append(features[name])
            if len(sources)<2:
                raise ValueError("Insufficient reference objects")
            centers = np.mean([np.mean(xs,axis=0) for xs in sources.values()],axis=0)
            x = query[name]
            if x.shape[1]==1:
                sim = -np.abs(x-centers.reshape(1,2))
            else:
                sim = unit(x) @ unit(centers).T
            diff = sim[:,0]-sim[:,1]
            votes = np.array([diff[0],-diff[1]])
            calls.append(np.mean((votes>0) + .5*(votes==0)))
            margin = float(diff[0]-diff[1])
            ranks.append(float(margin>0) + .5*(margin==0))
        per_object[obj] = dict(pairs=len(held),accuracy=float(np.mean(calls)),paired=float(np.mean(ranks)))
    return dict(accuracy=float(np.mean([v["accuracy"] for v in per_object.values()])),
                paired=float(np.mean([v["paired"] for v in per_object.values()])),per_object=per_object)


def audit(paths):
    rows = {(condition,t):[] for condition in CONDITIONS for t in OFFSETS}
    counts = {}
    physical = []
    for path in paths:
        with np.load(path) as p:
            obj, layout, t0 = str(p["object_name"]),int(p["layout"]),int(p["lift_start"])
            if layout==0:  # collection pilot
                continue
            counts[obj]=counts.get(obj,0)+1
            z, q = p["object_z"],p["q"]
            rise = z[:,-4:].mean(1)-z[:,t0]
            hand = q[:,-4:,2].mean(1)-q[:,t0,2]
            good = np.flatnonzero(rise>=.02)
            miss = np.flatnonzero(rise<=.005)
            eligible = len(good)==len(miss)==1 and min(hand)>=.03
            physical.append(dict(object=obj,layout=layout,eligible=bool(eligible),
                                 object_rise_cm=(100*rise).tolist(),hand_rise_cm=(100*hand).tolist()))
            if not eligible:
                continue
            order = [good[0],miss[0]]
            for condition in CONDITIONS:
                h = p[condition][order]
                for t in OFFSETS:
                    v = vectors(h,t0+t)
                    v["finger_opening"]=np.abs(q[order,t0+t,-1:]-q[order,t0+t,-2:-1])
                    rows[condition,t].append((obj,layout,v))
    if len(counts)!=10 or set(counts.values())!={5}:
        raise ValueError(f"Incomplete evaluation cohort: {counts}")
    report = {c:{t:{m:score(rows[c,t],m) for m in rows[c,t][0][2]} for t in OFFSETS} for c in CONDITIONS}
    return dict(checkpoint="geometry_s11", primary_step=16, pilot_layout_excluded=0, attempted=counts,
                eligible=len(rows["recorded",16]),trials=physical,metrics=report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("embed","score"))
    parser.add_argument("src",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    paths = sorted(args.src.glob("*.npz"))
    if args.mode=="embed":
        embed(paths,args.output)
    else:
        args.output.write_text(json.dumps(audit(paths),indent=2,allow_nan=False))
