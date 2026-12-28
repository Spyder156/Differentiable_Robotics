"""Reproduce the chart trial accounts from the HDD before releasing the worker."""
import json
import sys
from pathlib import Path
from chart_scores import run
from design import atomic


def verify(root):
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
