"""Make an offline analysis bundle from verified native recordings and summary receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile


def main(root):
    reader=root/"reader"
    snapshot=root/"matched-study.zip"
    draft=root/"matched-study.part"
    assets={}
    for path,_,names in os.walk(reader,followlinks=True):
        for name in names:
            p=Path(path)/name
            if p.is_file():assets[p.relative_to(reader).as_posix()]=p
    receipts={
        "pretrained":(root/"pretrained",("protocol.json","fit.json","deployment.json","native_parity.json",
                      "native_scores.json","training_schedules.json","public_weights_verified.txt","producer_hashes.json","extension.json","paired_clock.json","release_verified.json")),
        "displacement":(root.parent/"matched_dual_native/displacement",("stress_protocol.json","native_scores.json","complete.json")),
        "miniature":(root.parent/"matched_dual_native",("protocol.json","native_results.json","native_verified.json","native_worker_release.json","sensor_parity.json","schedule_crossover.json","return_heads_complete.json","constant6_control.json","mature_complete.json","compact_complete.json","event_alignment.json","strong_reference_parity.json")),
        "source_credit":(root/"credit",("protocol.json","headline.json","target_audit.json","late_controls.json","final_fit_protocol.json","verified.json")),
        "joint_fit":(root.parent/"matched_dual_actor",("fit.complete","training_verified.json","findings.json","native_training_gain.json","native_efficiency.json","delivery_verified.json"))}
    for study,(folder,files) in receipts.items():
        for name in files:
            if (folder/name).is_file():assets[f"receipts/{study}/{name}"]=folder/name
    with zipfile.ZipFile(draft,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as bundle:
        for name,p in sorted(assets.items()):bundle.write(p,name)
    with zipfile.ZipFile(draft) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist())==set(assets)
        for name in ("index.html","study.js","scratch/index.html","demonstration.html","receipts/pretrained/native_scores.json"):
            assert name in assets
    draft.replace(snapshot)
    with snapshot.open("rb") as stream:digest=hashlib.file_digest(stream,"sha256").hexdigest()
    rec=dict(files=len(assets),bytes=snapshot.stat().st_size,sha256=digest)
    (root/"offline_receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    return rec


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);print(main(p.parse_args().root))
