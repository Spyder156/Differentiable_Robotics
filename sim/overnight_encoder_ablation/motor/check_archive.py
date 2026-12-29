"""Read each archived episode and independently verify the ten-action native policy."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as r:
        for chunk in iter(lambda:r.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root):
    receipts = root / "motor_verification"
    producer = receipts / "producer.sha256"
    files = {}
    for line in producer.read_text().splitlines():
        value, relative = line.split("  ",1)
        assert relative not in files and digest(root / relative) == value, relative
        files[relative] = value
    results = collections.defaultdict(lambda:[0,0,0,0])
    starts = collections.defaultdict(dict)
    native_count = 0
    for path in sorted(files):
        if "/native/" not in path or not path.endswith(".npz"):
            continue
        relative = Path(path)
        arm = relative.parent.parent.name
        precision = "fp32" if relative.parts[0]=="camera_precision" else "bf16"
        with np.load(root / relative) as f:
            suite, task, init, actor = str(f["suite"]), int(f["task"]), int(f["init"]), str(f["actor"])
            seed = int(actor.rsplit("_",1)[-1])
            steps = int(f["steps"])
            assert np.array_equal(f["launch"], np.arange(0,steps,10))
            planned = np.concatenate([p[:10] for p in f["proposal"]])[:steps]
            assert np.array_equal(planned, f["a"]) and np.isin(planned[:,6], (-1,1)).all()
            assert files[f"{arm}/models/{arm}_{seed}.pt"] == str(f["checkpoint"])
            assert files[str(relative.parent.parent/"locks"/(actor+".json"))] == str(f["lock"])
            group = "unseen" if suite=="10" else "familiar"
            scores = results[arm,precision,group]
            scores[0] += 1
            scores[1] += bool(f["success"])
            subject = f["terminals"]
            scores[2] += bool(len(subject))
            scores[3] += bool(((f["rise"][:,subject]>=.025)&f["grasp"][:,subject]).any())
            key = (suite,task,init,seed)
            assert (arm,precision) not in starts[key]
            starts[key][arm,precision] = tuple(map(str,f["start"]))
        native_count += 1
    assert native_count == 960 and len(starts) == 240 and all(len(v)==4 for v in starts.values())
    base = json.loads((root / "motor_scores.json").read_text())
    cross = json.loads((root / "camera_precision/scores.json").read_text())
    assert base["observed"] == cross["additional_fp32_rollouts"] == 480
    for (arm,precision,group), counts in results.items():
        study = cross["groups"][group]["arms"][arm]["rates"][precision]
        assert counts == [study[k] for k in ("trials","successes","eligible","held_lift_25mm")]
    path = receipts / "verified.json"
    value = dict(physical_trajectories=native_count, paired_families=len(starts), producer_files=len(files), producer_manifest=digest(producer),
                 all_four_fingerprints_identical=sum(len(set(v.values()))==1 for v in starts.values()),
                 source_convention=digest(root/"source_batch_protocol.json"), scores={"/".join(key):v for key,v in results.items()},
                 counts=["trials","full goals","eligible named subjects","bilateral named lift >=25mm"])
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    print(json.dumps(verify(p.parse_args().root),indent=2))
