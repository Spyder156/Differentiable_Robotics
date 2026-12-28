"""Independently reproduce sealed long-instruction motor results from the HDD archive."""
import json
import sys
from pathlib import Path

from long_score import run


def verify(root):
    remote=json.loads((root/"long_scores.json").read_text())
    local=run(root,partial=True)
    # JSON object keys are strings after transport.
    assert json.loads(json.dumps(local))==remote and remote["complete"]
    n=len((root/"producer_sha256.txt").read_text().splitlines())
    assert n>800
    d=dict(physical_rollouts=remote["physical_rollouts"],folds=remote["folds"],exposure_folds=690,
           original_unexposed_reference=69,matched_digests=n,unique_scene_starts=remote["unique_scene_starts"])
    assert d["physical_rollouts"]==759 and d["folds"]=={"even":345,"odd":345,"reference":69}
    out=root/"verified.json";tmp=out.with_suffix(".part");tmp.write_text(json.dumps(d,indent=2));tmp.replace(out)


if __name__=="__main__":
    verify(Path(sys.argv[1]))

