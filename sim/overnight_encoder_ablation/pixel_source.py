"""Allow image training to start while the independent simulator finishes unpacking."""
import os
import sys
from pathlib import Path

import numpy as np

from pixel_protocol import digest

REVISION="f9e44c814b77203eaa57a6bdbbd535f21ede1415"
WEIGHT="d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"


def verify(root):
    assets=Path("/workspace/aktok")
    hub=assets/"hf/hub"
    original=hub/"models--facebook--dinov2-base"
    weight=hub/"blobs/1b/1b02d95733922f87e69d7f7a1deae9395dffa5f975b06a05fc0ff10a1a43c065"
    assert digest(weight)==WEIGHT
    assert (original/"refs/main").read_text().strip()==REVISION
    features=np.load(assets/"frames224/all_img.npy",mmap_mode="r")
    states=np.load(assets/"frames224/all_state.npy",mmap_mode="r")
    assert features.shape==(273465,224,224,3) and states.shape==(273465,8) and features.dtype==np.uint8
    assert np.isfinite(states[-1]).all() and np.ptp(features[-1])>0
    location=root/"cache/hf/hub/models--facebook--dinov2-base"
    snap=location/"snapshots"/REVISION
    snap.mkdir(exist_ok=True,parents=True)
    (location/"refs").mkdir(exist_ok=True)
    (location/"refs/main").write_text(REVISION)
    config=original/"blobs/5df0129f878aa42d71fa74d27a50f382d13ed71e"
    for name,target in [("model.safetensors",weight),("config.json",config)]:
        p=snap/name
        if not p.exists():p.symlink_to(target)
        assert p.resolve()==target.resolve()
    (root/"pixel_source.ready").write_text(WEIGHT+"\n")


if __name__=="__main__":
    verify(Path(sys.argv[1]))

