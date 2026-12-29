"""Select matched source blocks and recover their original two camera observations."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

AGES = (0, 6, 8, 10)


def order(value):
    return hashlib.sha256(("dual-flow-11/" + str(value)).encode()).hexdigest()


def register(root, archive):
    root.mkdir(parents=True, exist_ok=True)
    design = json.loads((archive / "source/design.json").read_text())
    episodes = archive / "source/data/ordered/episodes"
    roster, features = [], []
    for split, count in (("train", 4), ("validation", 1)):
        rows = design["splits"][split]
        for task in sorted({r["task"] for r in rows}):
            selected = sorted((r for r in rows if r["task"] == task), key=lambda r: order(r["id"]))[:count]
            for r in selected:
                with np.load(episodes / r["file"]) as z:
                    length = len(z["a"])
                    start = 7 + int(order(r["id"] + 2491)[:8], 16) % (length - 28)
                    ticks = start + np.array(AGES)
                    history = ticks[:, None] + np.arange(-7, 1)
                    views = np.stack([z["front"][history], z["wrist"][history]], axis=2)
                    previous = z["a"][history - 1].copy()
                    previous[history == 0] = 0
                    features.append((views, z["q"][history], previous, z["a"][ticks[:, None]+np.arange(10)]))
                    roster.append(dict(id=r["id"], task=task, file=r["file"], split=split, start=start))
    plan = dict(rows=roster, ages=AGES, block=16, baseline=8, horizon=10,
                fits=["fixed","direct","turn"], updates=500, seed=11,
                rationale="Same released pi05_libero checkpoint, same rank-16 trainable delta to its native flow velocity projection, same causal two-camera conditioning. Optimize the full 10-step flow target; adaptive fits also optimize expected error on the executed parts under a causal second-query hazard. Simulator goal is the evaluation, demonstration flow error is the training signal.",
                evaluation="Matched 2 action queries per complete 16 control ticks; native holds up to 10 predictions. First balanced 8 instructions at official init12, then expand with time. Report each completed paired wave and official frozen fixed8 as anchor. No heldout task transfer claim for this released LIBERO-tuned checkpoint.")
    (root / "protocol.json").write_text(json.dumps(plan, indent=2)+"\n")
    task_names = json.loads((archive/"inputs/tasks.json").read_text())
    with np.load(archive/"inputs/text_clip.npz") as text:
        goal = (text["tokens"]*text["mask"][...,None]).sum(1)/text["mask"].sum(1)[:,None]
        lookup = {str(v):i for i,v in enumerate(text["sentences"])}
        goal = np.stack([goal[lookup[task_names[str(r["task"])]]] for r in roster]).astype("f")
    v,q,a,f = map(np.stack,zip(*features))
    np.savez_compressed(root/"conditioning.npz", views=v, q=q, prev=a, actions=f, goal=goal)
    (root/"tasks.json").write_text(json.dumps(task_names))


def capture(protocol, history=False):
    import pyarrow.parquet as pq
    from PIL import Image
    rows=json.loads(protocol.read_text())["rows"]
    base=Path("/workspace/aktok/data/libero_full/data")
    front,wrist,states,actions=[],[],[],[]
    for r in rows:
        eid=r["id"]; path=base/f"chunk-{eid//1000:03d}"/r["file"].replace(".npz",".parquet")
        ticks=r["start"]+np.array([-4,-2,0,2,4,6,8,10] if history else AGES)
        data=pq.read_table(path,columns=["image","wrist_image","state","actions","episode_index","task_index","frame_index"])
        assert set(data["episode_index"].to_pylist())=={eid} and set(data["task_index"].to_pylist())=={r["task"]}
        assert np.array_equal(data["frame_index"].to_numpy(),np.arange(data.num_rows))
        for key,out in (("image",front),("wrist_image",wrist)):
            imgs=[]
            for tick in ticks:
                image=data[key][int(tick)].as_py()["bytes"]
                imgs.append(np.asarray(Image.open(io.BytesIO(image)).convert("RGB")))
            out.append(np.stack(imgs))
        states.append(np.asarray(data["state"].to_pylist(),dtype="f")[ticks])
        actions.append(np.asarray(data["actions"].to_pylist(),dtype="f")[ticks[:,None]+np.arange(10)])
    buf=io.BytesIO()
    np.savez_compressed(buf, front=front,wrist=wrist,q=states,a=actions)
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","capture","history"))
    parser.add_argument("path",type=Path)
    parser.add_argument("archive",type=Path,nargs="?")
    args=parser.parse_args()
    if args.mode=="register":register(args.path,args.archive)
    else:capture(args.path,args.mode=="history")
