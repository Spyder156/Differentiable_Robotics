"""Select a tabletop RGB target estimator on validation, then freeze blind XY."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from data import read_manifest
from relation import desired_object
try:
    from retry_localize import pixels_to_world  # Flat deployment layout on the pod.
except ImportError:
    from probe.retry_target.localize import pixels_to_world


def estimates(root, rows, camera):
    result=[]
    for row in rows:
        with np.load(root/'tracks'/Path(row['path']).name) as track:
            obj=desired_object(row['instruction'])
            uv=track['uv'][:,obj]
            confidence=track['confidence'][:,obj]
        if uv.shape!=(32,2) or not np.isfinite(uv).all():
            raise ValueError(f"Invalid observation geometry for {row['id']}")
        # First frames predate the lift. Confidence pooling only sees the prefix.
        candidates=[np.median(uv[:n],axis=0) for n in (4,8,16,32)]
        candidates.append(np.median(uv[np.argsort(-confidence[:16],kind='stable')[:4]],axis=0))
        result.append(pixels_to_world(np.array(candidates),np.asarray(camera['matrix']),camera['height']))
    return np.asarray(result)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(root):
    camera=json.loads((root/'camera.json').read_text())
    val=read_manifest(root/'validation.jsonl')
    test=read_manifest(root/'test.jsonl')
    if any('retry_xy' in row for row in test):raise ValueError('Expected blind test manifest')
    actual=np.asarray([r['retry_xy'] for r in val])
    val_xy=estimates(root,val,camera)
    errors=np.linalg.norm(val_xy-actual[:,None],axis=-1)*1000
    names=['first4','first8','first16','all32','confident4_of_first16']
    median=np.median(errors,axis=0);p90=np.percentile(errors,90,axis=0)
    best=int(np.argmin(median+.25*p90))
    meta=dict(rule='min(validation median + 0.25 * p90 distance)',selected=names[best],
        validation_mm={n:{'median':float(m), 'p90':float(p)} for n,m,p in zip(names,median,p90)},
        tracker_sha256=digest(root/'models/landmarks.pt'),camera_sha256=digest(root/'camera.json'),
        validation_sha256=digest(root/'validation.jsonl'))
    dest=root/'visual_targets_calibration.json';tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps(meta,indent=2)+'\n');tmp.replace(dest)
    xy=estimates(root,test,camera)[:,best]
    dest=root/'visual_targets.jsonl';tmp=dest.with_suffix('.part')
    tmp.write_text(''.join(json.dumps({'id':row['id'],'retry_xy':point.tolist()})+'\n' for row,point in zip(test,xy)))
    tmp.replace(dest)
    print('visual targets',names[best], 'median / p90 mm',median[best],p90[best], 'predictions',len(test),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    main(p.parse_args().root)
