"""Retirement barrier for the one ACT worker, requiring local verified native and fit files."""
import json,os,subprocess,time
from pathlib import Path
from verify import grade
from data import dump,sha
ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation/stock_act_pair')
def complete(root):
    windows={11:(400,1200,3600,9600,24000),22:(400,1200,3600,9600)}
    expected={f'{m}_{s}_{w}' for s,ws in windows.items() for w in ws for m in ('stock','mixed','turn')}
    checkpoints={p.stem for p in (root/'models').glob('*.json')}
    if not expected.issubset(checkpoints) or not (root/'parity/latency.json').exists():return
    extra=sorted(checkpoints-expected)
    if len(extra)!=1 or not extra[0].startswith('stock_11_'):return
    time_ref=json.loads((root/'models'/f'{extra[0]}.json').read_text())
    target=json.loads((root/'models/turn_11_24000.json').read_text())
    assert time_ref['training_gpu_seconds']>=target['training_gpu_seconds']
    tags={f'{m}_{s}_{w}_{c}' for s,ws in windows.items() for w in ws for m,c in (('stock','fixed'),('mixed','fixed'),('turn','fixed'),('turn','turn'))}
    tags.add(extra[0]+'_fixed')
    tags.add('turn_11_24000_neutral')
    for tag in tags:
        n=48 if '_11_24000_' in tag and not tag.endswith('neutral') else 16
        if len(list((root/'native'/tag).glob('*.json')))!=n:return
    metrics=grade(root)
    assert set(metrics['complete_cohorts'])==tags and metrics['verified_native']==736 and len(metrics['wide'])==4
    for tag in expected:
        m,s,w=tag.split('_');weights=json.loads((root/'models'/f'{tag}.json').read_text())
        e=json.loads((root/'parity'/f'exposures_{s}_{w}.json').read_text());assert e['draw']==weights['training_minibatch_digest']
    parity=json.loads((root/'cpu_parity.json').read_text());assert parity['max_action_difference']<5e-5
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.json','.pt','.npz') and p.relative_to(root).parts[0] in ('models','native','parity'))
    dump(root/'archive_manifest.json',{str(p.relative_to(root)):sha(p) for p in files})
    dump(root/'verified.json',dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),verified_native=metrics['verified_native'],verified_weights=metrics['verified_weights'],manifest=sha(root/'archive_manifest.json'),results=sha(root/'results.json'),stock_gpu_match=extra[0],signed_gpu_seconds=target['training_gpu_seconds'],stock_gpu_seconds=time_ref['training_gpu_seconds'],fixed_primary_starts=16,broad_instruction_count=40))
    return True
if __name__=='__main__':
    while not (ROOT/'worker/retired.json').exists():
        if complete(ROOT):break
        time.sleep(40)
