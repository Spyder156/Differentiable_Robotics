"""Retirement barrier for the one ACT worker, requiring local verified native and fit files."""
import json,os,subprocess,time
from pathlib import Path
from verify import grade
from data import dump,sha
ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation/stock_act_pair')
def read_weight(root,tag):return json.loads((root/'models'/f'{tag}.json').read_text())
def complete(root):
    windows={11:(400,1200,3600,9600,24000),22:(400,1200,3600,9600,24000)}
    expected={f'{m}_{s}_{w}' for s,ws in windows.items() for w in ws for m in ('stock','mixed','turn')}
    checkpoints={p.stem for p in (root/'models').glob('*.json')}
    if not expected.issubset(checkpoints) or not (root/'parity/latency.json').exists():return
    extra=sorted(checkpoints-expected)
    if len(extra)!=2 or not extra[0].startswith('stock_11_') or not extra[1].startswith('stock_22_'):return
    time_ref=json.loads((root/'models'/f'{extra[0]}.json').read_text())
    target=json.loads((root/'models/turn_11_24000.json').read_text())
    assert time_ref['training_gpu_seconds']>=target['training_gpu_seconds']
    replica=read_weight(root,extra[1]);target22=read_weight(root,'turn_22_24000');assert replica['training_gpu_seconds']>=target22['training_gpu_seconds']
    tags={f'{m}_{s}_{w}_{c}' for s,ws in windows.items() for w in ws for m,c in (('stock','fixed'),('mixed','fixed'),('turn','fixed'),('turn','turn'))}
    tags.update(x+'_fixed' for x in extra)
    tags.add('turn_11_24000_neutral')
    for tag in tags:
        n=48 if '_24000_' in tag and not tag.endswith('neutral') else 16
        if len(list((root/'native'/tag).glob('*.json')))!=n:return
    metrics=grade(root)
    assert set(metrics['complete_cohorts'])==tags and metrics['verified_native']==944 and len(metrics['wide'])==8
    for tag in expected:
        m,s,w=tag.split('_');weights=json.loads((root/'models'/f'{tag}.json').read_text())
        e=json.loads((root/'parity'/f'exposures_{s}_{w}.json').read_text());assert e['draw']==weights['training_minibatch_digest']
    parity=json.loads((root/'cpu_parity.json').read_text());assert parity['max_action_difference']<5e-5
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.json','.pt','.npz') and p.relative_to(root).parts[0] in ('models','native','parity'))
    dump(root/'archive_manifest.json',{str(p.relative_to(root)):sha(p) for p in files})
    dump(root/'verified.json',dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),verified_native=metrics['verified_native'],verified_weights=metrics['verified_weights'],manifest=sha(root/'archive_manifest.json'),results=sha(root/'results.json'),stock_gpu_match=extra[0],stock_gpu_match_replication=extra[1],signed_gpu_seconds=target['training_gpu_seconds'],stock_gpu_seconds=time_ref['training_gpu_seconds'],fixed_primary_starts=16,broad_instruction_count=40))
    return True
if __name__=='__main__':
    while not (ROOT/'worker/retired.json').exists():
        if complete(ROOT):break
        time.sleep(40)
