"""Apply the twin camera calibration frozen before motor training to new branch prefixes."""
import argparse
import json
from pathlib import Path
import sys

from evaluate import digest,read_rows,write_json,write_rows


def main(args):
    source=args.root if args.split=='validation' else args.root/'motor/fresh'
    sys.path.insert(0,str(args.policy_code.resolve()))
    from twin_retry import estimates
    if args.split=='test':
        manifests=sorted((source/'rows').glob('*.json'))
        if len(manifests)!=48:raise ValueError('Incomplete fresh motor cohort')
        rows=[r for path in manifests for r in json.loads(path.read_text())]
        if len(rows)!=96 or any('retry_xy' in r or 'replan_success' in r for r in rows):raise ValueError('Expected blind trials')
        write_rows(source/'test.jsonl',rows)
    else:
        rows=read_rows(source/'validation.jsonl')
    calibration=json.loads((args.root/'visual_targets_calibration.json').read_text())
    camera=json.loads((args.root/'camera.json').read_text())
    options=('first4','first8','first16','all32','confident4_of_first16')
    xy=estimates(source,rows,camera)[:,options.index(calibration['selected'])]
    targets=[dict(id=r['id'],retry_xy=v.tolist()) for r,v in zip(rows,xy)]
    out=args.root/'motor'/('validation_targets.json' if args.split=='validation' else 'fresh/targets.json')
    write_json(out,dict(targets=targets,calibration_sha256=digest(args.root/'visual_targets_calibration.json'),
                      camera_sha256=digest(args.root/'camera.json'),tracker_sha256=digest(args.root/'models/landmarks.pt')))
    print(out,len(targets),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--policy-code',type=Path,required=True);p.add_argument('--split',choices=('test','validation'),required=True)
    main(p.parse_args())
