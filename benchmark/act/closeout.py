"""After cancellation, preserve completed work and score only ordinary ACT's three held rungs."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

DEFAULT = Path('/media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1/act')


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def producer():
    root = Path('/workspace/standard_act')
    assert (root / 'drain').exists()
    dirs = ('models','cursors','runs','return','profiles','capture','registry','wide','followup',
            'intermediate_timing','warm','volume','neutral_clock','action_credit','code','logs','source/meta')
    files = [root / name for name in ('stats.json','source/verified.json','source/episodes.json')]
    for directory in dirs:
        files.extend(p for p in (root / directory).rglob('*') if p.is_file() and not p.is_symlink()
                     and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.part'))
    files.sort()
    result = {str(p.relative_to(root)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
    print(json.dumps(result), flush=True)


def verify(root):
    manifest = read(root / 'worker/stopped_producer.json')
    issues = []
    for name, file in manifest.items():
        local = root / name
        if not local.exists() or local.stat().st_size != file['bytes'] or sha(local) != file['sha256']:
            issues.append(name)
    if issues:
        (root / 'worker/stopped_remaining.txt').write_text('\n'.join(issues)+'\n')
        raise SystemExit(f'Archive requires {len(issues)} additional files: {issues[:12]}')
    roster = {c['id']:c for c in read(root/'registry/held.json')['cases']}
    rows = []
    baselines = {}
    for step in (2500,10000,40000):
        outcomes = {p.stem:read(p) for p in (root/'runs/held/native'/str(step)).glob('*.json')}
        assert set(outcomes)==set(roster) and len(roster)==80
        ck = read(root/'models'/f'native_{step}.json')
        assert ck['sha256'] == manifest[f'models/native_{step}.pt']['sha256']
        for cid,item in sorted(outcomes.items()):
            assert item['checkpoint_sha256']==ck['sha256']
            assert item['raw_sha256']==manifest[f'runs/held/native/{step}/{cid}.npz']['sha256']
            assert item['success'] == int(bool(item['goals']) and all(item['goals']))
            rows.append(dict(family='act',arm='native',seed=11,step=step,case_id=cid,success=item['success'],
                             initial_sha256=item['initial_sha256'], checkpoint_sha256=ck['sha256'],raw_sha256=item['raw_sha256'],
                             gpu_hours=ck['total_training_gpu_seconds']/3600,control_steps=item['controls'],plans=item['plans']))
        baselines[str(step)] = dict(solves=sum(x['success'] for x in outcomes.values()),n=80,
            per_suite={suite:sum(x['success'] for cid,x in outcomes.items() if roster[cid]['suite']==suite)
                      for suite in ('spatial','object','goal','10')},training_gpu_seconds=ck['total_training_gpu_seconds'])
    assert all(len({r['initial_sha256'] for r in rows if r['case_id']==cid})==1 for cid in roster)
    csv_file = root/'ordinary_act_held.csv'
    with csv_file.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    counts={}
    for name in manifest:
        parts=Path(name).parts
        if parts[0]=='runs' and parts[-1].endswith('.npz'):
            key='/'.join(parts[1:4]);counts[key]=counts.get(key,0)+1
    save(root/'worker/stopped_archive.json',dict(status='stopped by user; completed artifacts verified',
         verified_files=len(manifest),verified_bytes=sum(row['bytes'] for row in manifest.values()),
         producer_sha256=sha(root/'worker/stopped_producer.json'),existing_raw_counts=counts,
         ordinary_held=baselines,ordinary_csv_sha256=sha(csv_file),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(baselines),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='producer':producer()
    else:verify(DEFAULT)
