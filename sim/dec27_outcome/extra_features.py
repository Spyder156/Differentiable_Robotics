from pathlib import Path
import sys
import numpy as np
from generic import extract
import importlib.util
source='/workspace/aktok/grasp_branch/policy_code/landmarks.py'
spec=importlib.util.spec_from_file_location('rgb_landmarks',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
root=Path(sys.argv[1]);extract(root,'/dev/shm/dec27_repr/projections.npz')
tracker=m.LandmarkTracker('/workspace/aktok/grasp_branch/identity/models/landmarks.pt')
out=root/'inputs';out.mkdir(exist_ok=True)
for p in sorted((root/'native').glob('*.npz')):
    with np.load(p) as a:
        uv,cf=tracker(a['rgb'])
        np.savez_compressed(out/p.name,uv=uv,confidence=cf,**{k:a[k] for k in a.files if k!='rgb'})
