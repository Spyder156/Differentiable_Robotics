"""Register and execute a new layout pair with already frozen native-calibrated actors."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def seal(study,out):
    import register
    protocol=study/'native/online_rate_protocol.json';picked=study/'native/native_rate/threshold_lock.json';family=study/'models/family_11_9600.json'
    lock=json.loads(picked.read_text());fr=json.loads(family.read_text());assert lock['family']==digest(family)
    excluded=[0,7,8,12,13,17,18,26,34,36,41,47];key='fair-motion-source-cost-replication-20261230-v1'
    groups=(range(25),range(25,50));chosen=[min((hashlib.sha256(f'{key}|{idx}'.encode()).hexdigest(),idx)for idx in g if idx not in excluded)[1]for g in groups]
    assert chosen==[9,39]
    cases=register.cases(tuple(chosen),register.TASKS);early=[c for c in cases if c['task']in (0,4)]
    modes=('fixed','direct','turn');weights={}
    for m in modes:
        w=study/'models'/f'{m}_11_9600.pt';r=study/'models'/f'{m}_11_9600.json';assert fr['models'][m]==digest(w)==json.loads(r.read_text())['sha256']
        weights[m]=dict(mode=m,seed=11,steps=9600,sha256=digest(w),fit_receipt=digest(r),
                        initial_threshold=fr['thresholds'][m],threshold=fr['thresholds'][m] if m=='fixed' else lock['actors'][m]['selected_threshold'])
    enrolled=(('fixed','live'),('direct','live'),('turn','live'),('turn','donor'))
    spec=dict(preparation='Source-only thresholds frozen before previous comprehensive 18/34 target completion. No evaluation on these separate initial states before this registration.',
        layouts=chosen,excluded=excluded,selection_key=key,selection='Smallest SHA-256 in the two official-ID strata 0–24 and 25–49, using only IDs.',
        historical='Official states 9 and 39 have historical use with different policies. The new compact ACT family, physical threshold search and this campaign have never used them in training/tuning or native selection. Public demonstration initial-state exposure cannot be excluded.',
        source_lock_sha256=digest(picked),source_rate_protocol_sha256=digest(protocol),native_source_check_sha256=digest(study/'native/native_rate/source_check.json'),
        source_family_sha256=digest(family),code_sha256=digest(Path(__file__)),motor_source=digest(Path(__file__).with_name('native_rate.py')),
        source_cost=lock['practice'],weights=weights,cases=cases,initial_balanced_ids=[c['id']for c in early],
        jobs=[dict(id=c['id'],mode=m,clock=k,donor=c['donor'] if k=='donor' else None)for c in cases for m,k in enrolled],
        priority='First all 16 states of tasks 0 and 4 × four suites × both layouts, then the remaining 64 cases in original predeclared order, independently of any result. Four treatments at each case; no trainable variable changes.',
        primary='Final native task success and actual paid query counts. Pair directed-turn live vs identical signed donor and separately fixed/direct. Resample whole task identities; report familiar and withheld-long scopes separately. Frozen source thresholds and the unchanged 3..20 age limits apply throughout.')
    assert len(spec['jobs'])==320 and all(c['donor']!=c['id']for c in cases)
    raw=(json.dumps(spec,indent=2,sort_keys=True)+'\n').encode();out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():assert out.read_bytes()==raw
    else:
        tmp=out.with_suffix('.part');tmp.write_bytes(raw);tmp.replace(out)


def deploy(a):
    import torch
    from availability import capacity
    from native_rate import Native
    root=a.root;path=root/'cost_confirmation.json';reg=json.loads(path.read_text())
    assert reg['code_sha256']==digest(Path(__file__)) and reg['motor_source']==digest(root/'code/native_rate.py')
    assert reg['source_lock_sha256']==digest(root/'native_rate/threshold_lock.json')
    assert reg['native_source_check_sha256']==digest(root/'native_rate/source_check.json')
    assert reg['source_family_sha256']==digest(root/'models/family_11_9600.json')
    if not capacity(2_500_000_000+800_000_000*a.width,a.until,1_700_000_000):return
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');native=Native(a)
    try:
        native.protocol=digest(path);native.code=reg['code_sha256'];group='rate_replication/final/9600'
        for first in (True,False):
            subjects=[c for c in reg['cases']if (c['id']in reg['initial_balanced_ids'])==first]
            for m,k in [('fixed','live'),('direct','live'),('turn','live'),('turn','donor')]:
                assert native.family['models'][m]==reg['weights'][m]['sha256']
                native.panel(group,m,k,reg['weights'][m]['threshold'],subjects)
    finally:native.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seal',action='store_true');p.add_argument('--root',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--study');p.add_argument('--name');p.add_argument('--until',type=int);p.add_argument('--port',type=int);p.add_argument('--width',type=int)
    a=p.parse_args();seal(a.root,a.out) if a.seal else deploy(a)
