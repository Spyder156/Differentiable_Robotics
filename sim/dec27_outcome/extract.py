"""Encode each raw frame using the historical RGB-only landmark tracker."""
from pathlib import Path
import sys,time
import numpy as np
from landmarks import LandmarkTracker
root=Path(sys.argv[1]);out=root/'inputs';out.mkdir(exist_ok=True)
tracker=LandmarkTracker(sys.argv[2])
while len(list(out.glob('*.npz')))<252:
    for path in sorted((root/'native').glob('*.npz')):
        dest=out/path.name
        if dest.exists():continue
        with np.load(path) as a:
            uv,confidence=tracker(a['rgb'])
            with dest.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f,uv=uv,confidence=confidence,**{k:a[k] for k in a.files if k!='rgb'})
            dest.with_suffix('.part').replace(dest)
    time.sleep(2)
