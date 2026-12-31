"""Quantify first-query action changes from paired native states before the policies diverge."""
import argparse,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--mini',action='store_true')
    args=p.parse_args();root=args.root
    if args.mini:
        parents=sorted((root/'native').glob('*/*_parent_at8.npz'));base='_parent_at8';modes=['continue','one','two']
    else:
        parents=sorted((root/'native').glob('*_stock.npz'));base='_stock';modes=['frozen','joint'] if root.name=='attention_inertia' else ['current','state','turn']
    expected=96 if args.mini else (24 if root.name=='attention_inertia' else 80)
    assert len(parents)==expected
    summary={}
    for mode in modes:
        rows=[]
        for parent in parents:
            target=parent.with_name(parent.name.replace(base,'_'+mode+('_at8' if args.mini else '')))
            if not target.exists():
                alias=json.loads(target.with_suffix('.alias').read_text())
                target=target.with_name(alias['source'])
            with np.load(parent) as a,np.load(target) as b:
                assert np.array_equal(a['initial'],b['initial'])
                a0=a['plans'][0,:8];b0=b['plans'][0,:8];d=b0-a0
                assert np.isfinite(d).all()
                rows.append(dict(case=str(parent.relative_to(root)),translation=float(np.linalg.norm(d[:,:3],axis=1).mean()),
                                 rotation=float(np.linalg.norm(d[:,3:6],axis=1).mean()),
                                 gripper_sign_changes=int(np.count_nonzero((a0[:,6]>=0)!=(b0[:,6]>=0))),
                                 outcome_delta=int(b['success'])-int(a['success'])))
        summary[mode]=dict(n=len(rows),translation_mean=float(np.mean([r['translation'] for r in rows])),
                           rotation_mean=float(np.mean([r['rotation'] for r in rows])),gripper_sign_changes=sum(r['gripper_sign_changes'] for r in rows),
                           gripper_comparisons=8*len(rows),any_changed_at_origin=sum(bool(r['translation']+r['rotation']+r['gripper_sign_changes']) for r in rows),rows=rows)
    (root/'first_plan_changes.json').write_text(json.dumps(dict(scope='First eight commands from previously matched initial native observation, with common noise. Later states may differ.',arms=summary),indent=2)+'\n')
    print({k:(v['n'],v['translation_mean'],v['rotation_mean'],v['gripper_sign_changes']) for k,v in summary.items()})
if __name__=='__main__':main()
