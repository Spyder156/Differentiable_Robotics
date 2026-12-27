"""Verify the completed clock worker's independent studies before releasing its reservation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FLAGS=('natural.complete','forks.complete','readers.complete','redraw.complete','live.complete','broad.complete','fusion_live.complete',
       'continuous/capture.complete','continuous/features.complete','continuous/history.complete','continuous/gradients.complete',
       'continuous/gradient_native.complete','options/fits.complete','options/native_0.complete','options/native_1.complete',
       'metric_replication/fits.complete','metric_replication/native_0.complete','metric_replication/native_1.complete',
       'metric_controls/fits.complete','metric_controls/native_0.complete','metric_controls/native_1.complete','act_metric/verified.json')


def verify(root):
    missing=[p for p in FLAGS if not (root/p).is_file()]
    if missing:raise ValueError('Still pending '+', '.join(missing))
    broad=json.loads((root/'broad_selected.json').read_text())['selected']
    cols=len(broad['hard']+broad['easy'])*5+len(broad['middle'])*7
    counts={'natural/*.npz':200,'branches_train/*.npz':96,'branches_val/*.npz':32,'branches_test/*.npz':96,
            'draws/*.npz':72,'live/*.npz':192,'broad_screen/*.npz':156,'broad_test/*.npz':4*cols,'fusion_live/*.npz':96,
            'continuous/scenes/*.npz':66,'continuous/features/*.npz':66,'continuous/history/*.npz':66,
            'continuous/gradients/*.json':9,'continuous/results/*.json':7,'continuous/gradient_native/*.npz':198,
            'metric_replication/old/*.json':432,'metric_replication/new/*.json':288,'metric_replication/withheld/*.json':72,
            'act_metric/models/*.pt':8,'act_metric/models/*.json':8,'act_metric/test/*.npz':400,
            'metric_controls/models/*.pt':8,'metric_controls/models/*.json':8,'metric_controls/trials/*/*.json':672,
            'metric_replication/models/*.pt':21,'options/models/*.pt':12,'options/models/*.json':12,'options/native/*.json':480,'options/*_parity_*.json':24}
    manifest={}
    for pattern,want in counts.items():
        files=sorted(root.glob(pattern))
        if len(files)!=want:raise ValueError((pattern,want,len(files)))
        h=hashlib.sha256()
        for f in files:
            if f.stat().st_size<5:raise ValueError(f)
            h.update(str(f.relative_to(root)).encode());h.update(hashlib.sha256(f.read_bytes()).digest())
        manifest[pattern]=dict(count=len(files),sha256=h.hexdigest())
    for p in (root/'continuous/gradient_native').glob('*.npz'):
        with np.load(p) as f:
            if not(np.isfinite(f['error_mm']).all() and (f['error_mm'][:,2]==0).all()):raise ValueError(p)
    if any(json.loads((root/'live_parity.json').read_text())['decision_mismatches'].values()):raise ValueError('Clock timing parity')
    for f in (root/'options').glob('*_parity_*.json'):
        if not json.loads(f.read_text())['identical_cut_ticks']:raise ValueError(f)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();r=verify(a.root)
    if a.out:a.out.write_text(json.dumps(r,indent=2))
    else:print(json.dumps(r,sort_keys=True))
