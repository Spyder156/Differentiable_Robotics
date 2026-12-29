"""Small shared evidence and paired-risk operations."""
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def paired(a, b, tasks):
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    tasks = np.asarray(tasks)
    assert len(a) == len(b) == len(tasks)
    assert set(np.unique(a)).issubset({0, 1}) and set(np.unique(b)).issubset({0, 1})
    if not len(a):
        return None
    d = a-b
    unique = np.unique(tasks)
    sums = np.array([d[tasks==t].sum() for t in unique])
    sizes = np.array([(tasks==t).sum() for t in unique])
    pick = np.random.default_rng(291229).integers(len(unique), size=(20000,len(unique)))
    draws = 100*sums[pick].sum(1)/sizes[pick].sum(1)
    return dict(n=len(a),tasks=len(unique),a=int(a.sum()),b=int(b.sum()),
                rescued=int((d>0).sum()),spoiled=int((d<0).sum()),both=int((a*b).sum()),
                neither=int(((1-a)*(1-b)).sum()),points=float(100*d.mean()),
                cluster_ci_points=np.quantile(draws,[.025,.975]).tolist())
