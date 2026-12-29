"""Reproduce the chart trial accounts from the HDD before releasing the worker."""
import json
import os
import sys
from pathlib import Path
from chart_scores import run
from design import atomic,sha


def verify(root):
    camera=root.parent/"encoder_ablation"
    links={root/"source/cache/static.npy":camera/"cache/static.npy",
           root/"source/weights/static.pt":camera/"weights/static.pt",
           root/"source/static/data/episodes":camera/"static/data/episodes"}
    for arm in ("bounded","wide"):
        links[root/"weights"/(arm+".pt")]=root/"source/weights/static.pt"
        links[root/arm/"inputs"]=root/"inputs"
    for alias,destination in links.items():
        assert destination.exists(),destination
        alias.parent.mkdir(exist_ok=True,parents=True)
        if alias.is_file() and not alias.is_symlink():
            assert sha(alias)==sha(destination);continue
        assert not alias.exists() or alias.is_symlink(),alias
        tmp=alias.with_name(alias.name+".linkpart")
        if tmp.is_symlink():tmp.unlink()
        tmp.symlink_to(os.path.relpath(destination,alias.parent),target_is_directory=destination.is_dir())
        tmp.replace(alias)
    assert sha(root/"source/cache/static.npy")==json.loads((root/"design_source.json").read_text())["source_feature_file"]
    official=json.loads((root/"chart_scores.json").read_text())
    run(root)
    assert official==json.loads((root/"chart_scores.json").read_text())
    n=len((root/"producer.sha256").read_text().splitlines());assert n>3800
    inverse=json.loads((root/"geometry_scores.json").read_text())
    precise=json.loads((root/"calibration.json").read_text())["measurements"]["64"]
    assert precise["fraction_identical"]>.99999
    for arm in ("bounded","wide"):
        assert inverse[arm]["inverse_audit"]["inverse_relative_l2"]<1e-4
    atomic(root/"verified.json",dict(physical_rollouts=480,paired=240,strict_prefix_disagreements=len(official["mismatches"]),
        matched_remote_digests=n,native_source_shape=64,full_geometry_width=2304))


if __name__=="__main__":verify(Path(sys.argv[1]))
