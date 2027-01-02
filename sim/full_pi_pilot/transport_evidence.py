"""Package independently recheckable compact physical evidence alongside each full recorded trial."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path("/workspace/full_pi_pilot")
NATIVE=ROOT/"native"


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    out=NATIVE/"evidence";out.mkdir(exist_ok=True)
    while True:
        for path in sorted((NATIVE/"trials").glob("*/*/*.npz")):
            target=out/path.relative_to(NATIVE/"trials")
            if target.exists():continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with np.load(path,allow_pickle=False) as d:
                small={k:d[k] for k in ("case","checkpoint","checkpoint_sha","clauses","goal","terminal_flags","initial","final","open","age","score","q","a","requested","time_s","instruction")}
                small["trajectory_sha"]=sha(path)
                np.testing.assert_array_equal(small["a"],np.clip(small["requested"],-1,1))
                launch=small["open"];ticks=np.arange(len(small["a"]));j=np.searchsorted(launch,ticks,side="right")-1
                np.testing.assert_array_equal(d["plans"][j,ticks-launch[j]],small["requested"])
                assert bool(small["goal"])==bool(small["terminal_flags"].all())
                small["proposals_sha"]=hashlib.sha256(np.ascontiguousarray(d["plans"]).tobytes()).hexdigest()
            part=target.with_suffix(".part")
            with part.open("wb") as h:np.savez_compressed(h,**small)
            part.replace(target)
        for parent in sorted((NATIVE/"trials").glob("*/*/verified.json")):
            dest=out/parent.parent.relative_to(NATIVE/"trials")/"verified.json"
            if dest.exists():continue
            group=json.loads(parent.read_text())
            if any(not (dest.parent/(i+".npz")).exists() for i in group["files"]):continue
            files={}
            for i,h in group["files"].items():
                p=dest.parent/(i+".npz")
                with np.load(p) as d:assert str(d["trajectory_sha"])==h
                files[i]=sha(p)
            p=dest.with_suffix(".tmp")
            p.write_text(json.dumps(dict(group_sha=sha(parent),files=files),indent=2));p.replace(dest)
        if (NATIVE/"completed_exports.json").exists():return
        time.sleep(15)


if __name__=="__main__":main()
