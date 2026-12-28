"""Seal complete outputs on the worker and verify every scientific payload again on the HDD."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(2*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def make(root):
    # The approved bounded-force replication must be durable before retiring this worker.
    while not (root/"gentle/published.json").is_file():
        time.sleep(12)
    for tag in ("data.complete","features.complete","heads.complete","scores.complete","turns.complete",
                "turns_null.complete","turns_orthogonal.complete","initial_audit.complete","recovery/live_test.complete",
                "index.html","publication/architecture.pdf","publication/physical_pair.pdf","publication/matched_outcomes.pdf","tracking/localization_scale.json","tracking/outcomes.json","control_reader/index.html","loss_labels.complete","revision_precision.json","realized_motion.json","visible_changes.json","turn_ensembles.complete","stratified.complete","binding.complete","atlas.complete","sensory_split.complete","latency.complete","physics_inventory.json","recovery/outcomes.json","summary.json","summary.md","reader/index.html"):
        assert (root/tag).exists(),tag
    counts={"data":3590,"loss_labels":3590,"features":3590,"turns/raw":3590,"models":39,"observers_unpaired":6,
            "observers_shuffled":3,"observers_permuted":3,"recovery/prefix":240,"recovery/branches":960,"recovery/live":27,
            "gentle/data/source":640,"gentle/data/newlayout":448,"gentle/data/newtask":140,"tracking/fit":480,"tracking/prefix":90,"tracking/paths":450,"tracking/live":27}
    for group,n in counts.items():
        pat="*.pt" if group in ("models","observers_unpaired","observers_shuffled","observers_permuted") else "*.npz"
        got=len(list((root/group).rglob(pat)))
        assert got==n,(group,got,n)
    turn_files=list((root/"turn_retrieval").glob("*.json"))
    assert len(turn_files)==44
    for path in turn_files:
        metrics=json.loads(path.read_text())["tests"];assert len(metrics)==24,(path.name,len(metrics))
        assert "ref_lift_h4/turn/signed_full_gallery" in metrics
    assert len(list((root/"scores").rglob("summary.json")))==117
    ignore={"dino","sim.tar.gz","logs","scratch","worker","__pycache__","preview","remote_complete.json","remote_hashes.jsonl",
            "local_verification.json","budget_guard.json","urgent_archive.json","reader.zip"}
    files=[]
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel=f.relative_to(root)
        if any(p in ignore for p in rel.parts) or f.suffix in (".part",".tmp",".pyc"):
            continue
        files.append(dict(path=str(rel),size=f.stat().st_size,sha256=sha(f)))
    out=root/"remote_hashes.jsonl"
    tmp=out.with_suffix(".part")
    tmp.write_text("".join(json.dumps(row,separators=(",",":"))+"\n" for row in files));tmp.replace(out)
    att=dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),counts=counts,n_files=len(files),n_bytes=sum(x["size"] for x in files),
             sha256_manifest=sha(out),python=sys.version,platform=platform.platform())
    dest=root/"remote_complete.json";tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(att,indent=2)+"\n");tmp.replace(dest)


def verify(root):
    seal=json.loads((root/"remote_complete.json").read_text());out=root/"remote_hashes.jsonl"
    assert sha(out)==seal["sha256_manifest"]
    done=[]
    for line in out.read_text().splitlines():
        r=json.loads(line);p=root/r["path"]
        if not p.is_file() or p.stat().st_size!=r["size"] or sha(p)!=r["sha256"]:
            raise ValueError(("HDD mismatch",r["path"]))
        done.append(r)
    assert len(done)==seal["n_files"] and sum(r["size"] for r in done)==seal["n_bytes"]
    target=root/"local_verification.json";tmp=target.with_suffix(".part")
    tmp.write_text(json.dumps(dict(verified_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),checked=len(done),
                                   bytes=seal["n_bytes"],sha256_manifest=sha(out)),indent=2)+"\n");tmp.replace(target)
    print(target.read_text())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["seal","verify"]);p.add_argument("root",type=Path);a=p.parse_args()
    (make if a.action=="seal" else verify)(a.root)
