"""Persist the remote feature stream atomically on the HDD and reconnect the two compact source views."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);t=path.with_suffix(".part")
    t.write_bytes(data);t.replace(path)


def run(root):
    source=root.parent/"encoder_ablation"
    sys.path.insert(0,"sim/overnight_encoder_ablation")
    from export_features import project
    specs=json.loads((source/"ordered/data/design.json").read_text())["splits"]
    byfile={r["file"]:r for r in specs["train"]+specs["validation"]}
    timeline={e["ep"]:e["start"] for e in json.loads((root.parent/"camera_chart/source/index.json").read_text())}
    manifests={arm:{} for arm in ("ordered","static")}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|") as inp:
        for obj in inp:
            parts=Path(obj.name).parts
            assert obj.isfile() and len(parts)<=2 and all(x not in ("","..",".") for x in parts)
            blob=inp.extractfile(obj).read();assert len(blob)==obj.size
            if parts==("source_counts.json",):
                write(root/"wrist/source_counts.json",blob)
                continue
            arm,filename=parts
            if arm=="episodes":
                assert filename in byfile
                with np.load(io.BytesIO(blob)) as wrist:
                    r=byfile[filename];assert r["task"]==int(wrist["task"]) and r["id"]==int(wrist["episode"])
                    q,a=wrist["q"],wrist["a"]
                    for kind in manifests:
                        with np.load(source/kind/"data/episodes"/filename) as f:
                            assert np.array_equal(q,f["q"]) and np.array_equal(a,f["a"])
                            front=f["inertia"];wr=wrist[kind];assert front.shape==wr.shape==(len(q),17,32)
                        buf=io.BytesIO();np.savez(buf,front=front,wrist=wr,q=q,a=a)
                        write(root/kind/"source/data"/kind/"episodes"/filename,buf.getvalue())
            else:
                assert arm in manifests
                target=root/arm/"source"/arm
                if filename=="wrist_projection.npz":
                    if (target/filename).is_file():assert (target/filename).read_bytes()==blob
                    write(target/filename,blob)
                elif filename=="pairs_raw.npz":
                    with np.load(source/arm/"data/projections.npz") as f:p=dict(f)
                    with np.load(io.BytesIO(blob)) as d, np.load(source/arm/"sensor_pairs.npz") as old:
                        front=project(d["front_raw"],p);truth=old["v1c"]
                        same=(front==truth).mean()
                        diff=float(np.max(abs(front.astype("f")-truth.astype("f"))))
                        assert np.array_equal(d["episode_tick"],old["episode_tick"])
                        ix=[timeline[int(i)]+int(t) for i,t in d["episode_tick"]]
                        original_raw=np.load(source/"cache"/(arm+".npy"),mmap_mode="r")[ix]
                        write(target/"raw_calibration.npz",blob)
                        assert np.array_equal(d["front_raw"],original_raw),arm
                        assert np.array_equal(front,project(original_raw,p)),arm
                        buf=io.BytesIO();np.savez(buf,front=truth,wrist=d["wrist"],front_rgb=d["front_rgb"],wrist_rgb=d["wrist_rgb"],episode_tick=d["episode_tick"])
                        write(target/"sensor_pairs.npz",buf.getvalue())
                        write(target/"exterior_source_parity.json",json.dumps(dict(n=len(front),shape=list(front.shape),raw_exterior_coordinates_exact=bool(np.array_equal(original_raw,d["front_raw"])),matched_local_projection_exact=True,original_projected_fraction_exact=float(same),original_projected_maximum_difference=diff)).encode())
                else:raise ValueError(filename)
    counts=json.loads((root/"wrist/source_counts.json").read_text())
    for arm in manifests:
        base=root/arm/"source";folder=base/"data"/arm/"episodes";files=sorted(folder.glob("*.npz"))
        assert len(files)==1314 and set(f.name for f in files)==set(byfile)
        sums={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        write(base/arm/"episode_digests.json",json.dumps(sums,sort_keys=True).encode())
        write(base/arm/"source_ready.json",json.dumps(dict(**counts,arm=arm,front_matches_source_exactly=True,
              episode_manifest=hashlib.sha256((base/arm/"episode_digests.json").read_bytes()).hexdigest())).encode())
    print("1314 synchronized source episodes verified per camera.",file=sys.stderr,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
