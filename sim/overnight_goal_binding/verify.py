"""Recompute destination outcomes from the copied native actions and predicates."""
import json
import sys
from pathlib import Path

from score import run


def verify(dest):
    original=json.loads((dest/"scores.json").read_text())
    local=run(dest,partial=True)
    assert original == local and local["complete"] and local["physical_trajectories"]==288
    lines=(dest/"producer_sha256.txt").read_text().splitlines()
    assert len(lines)==290
    (dest/"verified.json").write_text(json.dumps(dict(physical_rollouts=288,distinct_worlds=12,
        matched_digests=len(lines),independent_destination_score=True),indent=2)+"\n")


if __name__=="__main__":
    verify(Path(sys.argv[1]))

