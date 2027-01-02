"""Register a paired, all-suite LIBERO learning-curve benchmark before scoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


STUDY = "libero_backend_v1"
REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
HORIZONS = {"spatial": 220, "object": 280, "goal": 300, "10": 520}


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def seal(path, obj):
    content=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.is_file():
        if content != path.read_bytes():
            raise ValueError(f"Registration differs from the sealed file at {path}")
    else:
        path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def register(meta, destination):
    destination.mkdir(parents=True,exist_ok=True)
    instructions=[json.loads(l) for l in (meta/"tasks.jsonl").read_text().splitlines()]
    names={r["task"]:int(r["task_index"]) for r in instructions}
    raw=[json.loads(l) for l in (meta/"episodes.jsonl").read_text().splitlines()]
    assert len(names)==40 and set(names.values())==set(range(40))
    assert len(raw)==1693 and len({r["episode_index"] for r in raw})==len(raw)
    by_task={i:[] for i in names.values()}
    for r in raw:
        [name]=r["tasks"]
        by_task[names[name]].append(int(r["episode_index"]))
    episodes=[]
    for task,ids in sorted(by_task.items()):
        ids.sort(key=lambda i:fingerprint(f"{STUDY}/demo/{task}/{i}"))
        assert len(ids)>=24
        episodes.extend(dict(id=i,task=task,split="train" if j<20 else "validation") for j,i in enumerate(ids[:24]))
    assert Counter(r["split"] for r in episodes)=={"train":800,"validation":160}
    # Keep early acquisition balanced across instructions if fetching is interrupted.
    episodes.sort(key=lambda r:fingerprint(f"{STUDY}/order/{r['id']}"))

    def starts(layouts, role):
        rows=[]
        for layout in layouts:
            for task in range(10):
                for suite,horizon in HORIZONS.items():
                    cid=f"{suite}_t{task:02d}_i{layout:02d}"
                    noise=int(fingerprint(f"{STUDY}/{role}/{cid}")[:8],16)
                    rows.append(dict(id=cid,suite=suite,task=task,layout=layout,horizon=horizon,noise=noise))
        return rows

    held=starts([17,43],"held")
    source=starts([3,13,23,33],"reward_source")
    assert not {r["id"] for r in held} & {r["id"] for r in source}
    files={"episodes.json":episodes,"held.json":dict(cases=held),"source_starts.json":dict(cases=source)}
    digests={name:seal(destination/name,data) for name,data in files.items()}
    return seal(destination/"registration.json",dict(
        study=STUDY,public_dataset="physical-intelligence/libero",revision=REVISION,
        files=digests,training_episodes=800,validation_episodes=160,held_starts=len(held),
        instructions=40,held_layouts=[17,43],outcome="Official LIBERO whole-instruction success before suite horizon",
        scope="All forty instructions are represented in training. Evaluation layouts are reserved from outcome training. No claim of unseen instructions or an official leaderboard submission.",
        initialization="From random model weights within each family; no pretrained perception, action motor or language weights. Both arms can use the same tokenizer and train-only normalization."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta",type=Path);parser.add_argument("destination",type=Path)
    args=parser.parse_args();print(register(args.meta,args.destination))
