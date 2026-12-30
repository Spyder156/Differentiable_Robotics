"""Freeze source identities and require a separate joint-release receipt before any reserved reset."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def cases(registry):
    reg=registry['roster'];rows=[]
    for task in reg['task_indices']:
        for suite in reg['suites']:
            for j,init in enumerate(reg['layouts']):
                ident=f'{suite}_t{task:02d}'
                rows.append(dict(id=f'{ident}_i{init:02d}_nominal',suite=suite,task=task,init=init,dy=0.,disturbance='nominal',
                      donor=f'{ident}_i{reg["layouts"][1-j]:02d}_nominal',exposure='withheld_long' if suite=='10' else 'familiar'))
    assert len(rows)==16 and {c['init']for c in rows}=={13,47};return rows


def seal(registry,models,out):
    reg=json.loads(registry.read_text());family=models/'family_11_2400.json';fr=json.loads(family.read_text())
    assert set(fr['models'])=={'fixed','direct','turn'}
    meta={}
    for m,d in fr['models'].items():
        f=models/f'{m}_11_2400.pt';r=f.with_suffix('.json');fit=json.loads(r.read_text())
        assert d==digest(f)==fit['weights'] and fit['steps']==2400 and fit['seed']==11
        assert fit['calibration']['threshold']==fr['thresholds'][m]
        meta[m]=dict(checkpoint=d,receipt=digest(r),source_calibrated_threshold=fr['thresholds'][m],source=fit['source'])
    result=dict(protocol_sha256=digest(registry),code_sha256=digest(Path(__file__)),case_rows=cases(reg),
        family_sha256=digest(family),models=meta,treatments=['fixed_11_live','direct_11_live','turn_11_live','turn_11_donor'])
    data=(json.dumps(result,indent=2,sort_keys=True)+'\n').encode()
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():assert out.read_bytes()==data
    else:
        tmp=out.with_suffix('.part');tmp.write_bytes(data);tmp.replace(out)


def native(args):
    # This entry point is called only after a separate explicit release from both owners.
    import supplement
    root=args.root;lock=root/'weights_lock.json';release=root/'joint_release.json';reg=root/'reserve_protocol.json'
    agreed=json.loads(release.read_text());pre=json.loads(lock.read_text())
    assert agreed['authorized'] and agreed['weights_lock_sha256']==digest(lock) and agreed['registry_sha256']==pre['protocol_sha256']==digest(reg)
    assert pre['code_sha256']==digest(Path(__file__)) and pre['case_rows']==cases(json.loads(reg.read_text()))
    assert pre['family_sha256']==digest(root/'models/intact/family_11_2400.json')
    data=json.loads((root/'supplement_protocol.json').read_text());assert data['release_sha256']==digest(release) and data['source_lock_sha256']==digest(lock)
    def enrollment(_,spec,cover):
        for mode in ('fixed','direct','turn'):
            group='reserve/final/2400';clocks=['live','donor'] if mode=='turn' else ['live']
            yield mode,[(group,mode+'_11_'+c,c,case) for c in clocks for case in pre['case_rows']]
    supplement.plans=enrollment;args.study='intact';supplement.run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seal',action='store_true');p.add_argument('--registry',type=Path);p.add_argument('--models',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--study');p.add_argument('--name');p.add_argument('--root',type=Path);p.add_argument('--until',type=int);p.add_argument('--port',type=int);p.add_argument('--width',type=int)
    args=p.parse_args();seal(args.registry,args.models,args.out) if args.seal else native(args)
