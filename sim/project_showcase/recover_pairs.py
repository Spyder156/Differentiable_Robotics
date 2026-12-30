"""Recover exact native frames with an existing project simulator and archive source hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np


def digest(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def validate(target, source, original_sha):
    assert sha256(source.read_bytes()).hexdigest() == original_sha
    with np.load(target) as hd, np.load(source) as small:
        assert int(hd["steps"]) == int(small["steps"])
        assert bool(hd["success"]) == bool(small["success"])
        np.testing.assert_array_equal(hd["initial"], small["initial"])
        n = int(small["steps"]) + 1
        signatures = small["signatures"]
        thumbs = {t:i for i,t in enumerate(small["frames"])}
        receipt = {}
        for j,k in enumerate(("front","wrist")):
            ticks = hd[k+"_frames"]; samples = hd[k]; low = small[k]
            assert len(samples) == len(ticks) and np.all(np.diff(ticks)>0)
            assert samples.shape[1:]==(256,256,3) and samples.dtype==np.uint8
            for t, image in zip(ticks,samples):
                assert 0 <= t < n and digest(image) == signatures[t,j]
                if t in thumbs:
                    np.testing.assert_array_equal(image[::4,::4],low[thumbs[t]])
            missing=np.setdiff1d(np.arange(n),ticks)
            receipt[k+"_verified"] = len(ticks)
            receipt[k+"_first_unverified"] = int(missing[0]) if len(missing) else None
        assert len(hd["q_exact"]) == len(hd["replay_done"]) == n
        receipt.update(controls=n, source_sha256=original_sha, verified_file_sha256=sha256(target.read_bytes()).hexdigest(),
                       reset_solver_sha_match=bool(str(hd["replay_fingerprint"])==str(small["initial"][0])),
                       exact_state_controls=int(hd["q_exact"].sum()),
                       largest_coordinate_delta=float(hd["q_max_error"].max()),
                       source_success=bool(small["success"]), replay_terminal_success=bool(hd["replay_done"][-1]),
                       terminal_flags_all_identical=bool(np.array_equal(hd["replay_done"],
                           np.r_[np.zeros(n-1,bool), bool(small["success"])])))
        return receipt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path); ap.add_argument("--host", required=True); ap.add_argument("--port",type=int, required=True)
    ap.add_argument("--key",type=Path,required=True); ap.add_argument("--sim-port",type=int,default=32870)
    ap.add_argument("--remote-workdir",required=True); args=ap.parse_args()
    repo=Path(__file__).resolve().parents[2]
    out=args.root/"project_hd_source";out.mkdir(exist_ok=True)
    remote=shlex.quote(args.remote_workdir)
    base=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10","-i",str(args.key),"-p",str(args.port),args.host]
    subprocess.run(base+[f"mkdir -p {remote}"],check=True)
    with tempfile.TemporaryFile(dir=out) as tar:
        subprocess.run(["tar","-cf","-","-C",str(repo/"sim/project_showcase"),"recover_native_cameras.py",
                        "-C",str(repo/"sim"),"sim_client.py","sim_server.py"],stdout=tar, check=True)
        tar.seek(0);subprocess.run(base+[f"tar -C {remote} -xf -"],stdin=tar,check=True)
    recordings=json.loads((args.root/"project/recordings/manifest.json").read_text())
    sources={}
    for eg in recordings["examples"]:
        for arm in ("geometric","stock"):
            s=eg[arm]
            sources[s["source"]] = s["sha256"]

    def run(job):
        index,(rel,source_sha)=job
        pieces=Path(rel).parts
        target=out.joinpath(pieces[0],*pieces[2:])
        target.parent.mkdir(parents=True,exist_ok=True)
        source=args.root/rel
        partial=target.with_suffix(".part")
        if not target.is_file():
            cmd=(f"cd {remote} && env PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "
                 f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 recover_native_cameras.py {args.sim_port+index}")
            with source.open("rb") as inp, partial.open("wb") as handle:
                subprocess.run(base+[cmd],stdin=inp,stdout=handle,check=True)
            stats=validate(partial,source,source_sha)
            partial.replace(target)
        else:
            stats=validate(target,source,source_sha)
        stats["path"]=str(target.relative_to(out))
        target.with_suffix(".json").write_text(json.dumps(stats,indent=2)+"\n")
        print(rel,stats["controls"],stats["front_verified"],stats["wrist_verified"],flush=True)
        return rel,stats

    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts=dict(pool.map(run,enumerate(sources.items())))
    info={"schema":1,"native_shape":[256,256,3],"policy_shape":[64,64,3],
          "archive":"Full-frame SHA256 must equal the saved per-view, per-control signature. Unmatched views are absent. Original low-resolution previews are untouched.",
          "sources":receipts}
    tmp=out/"manifest.part.json"
    tmp.write_text(json.dumps(info,indent=2)+"\n");tmp.replace(out/"manifest.json")


if __name__=="__main__":
    main()
