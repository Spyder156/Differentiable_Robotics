"""Seal completed study evidence, preserving modeled inputs, actual outcomes and diagnostic ancestry."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while data:=f.read(1024**2):h.update(data)
    return h.hexdigest()


def run(root):
    summary=json.loads((root/'audit/summary.json').read_text())
    if summary['counts']!=summary['planned']:raise RuntimeError('Incomplete native outcome cohorts')
    for key,n in [('actors',9),('followers',4),('routers',18),('episodic',18)]:
        if len(summary[key])!=n:raise RuntimeError('Missing completed '+key)
    if len(list((root/'conditioning').glob('*.json')))!=18:raise RuntimeError('Missing sensory controls')
    predicates=list((root/'predicates').glob('*/*.json'))
    if len(list((root/'adaptation').glob('*.json')))!=18:raise RuntimeError('Missing native adaptation comparisons')
    if len(list((root/'joint').glob('*.json')))!=9:raise RuntimeError('Missing joint gradient training')
    if len(list((root/'joint_parity').glob('*.json')))!=9:raise RuntimeError('Missing causal prefix fidelity')
    if len(list((root/'reward').glob('clock_pairs_*.json')))!=2 or len(list((root/'reward').glob('numeric_*.json')))!=2:raise RuntimeError('Missing on-policy timing and numerical audits')
    if len(list((root/'reward/models').glob('*.json')))!=8:raise RuntimeError('Missing terminal-success updates')
    if len(list((root/'reward/source').glob('*/*.npz')))!=192 or len(list((root/'reward/validation').glob('*/*.npz')))!=60:raise RuntimeError('Incomplete native terminal-reward phase')
    if not (root/'sources/runtime.json').exists():raise RuntimeError('Missing model and source dependency hashes')
    if len(list((root/'shuffles').glob('*.json')))!=27:raise RuntimeError('Missing matched cut permutations')
    if len(list((root/'clock_geometry').glob('*.json')))!=9:raise RuntimeError('Missing temporal route geometry audit')
    if len(list((root/'ema/models').glob('*.json')))!=3:raise RuntimeError('Missing matched EMA motor fits')
    if len(predicates)!=72:raise RuntimeError('Missing native goal replays')
    training=sorted((root/'native/train').glob('*/*.npz'))
    if len(training)!=432:raise RuntimeError('Missing registered native reward training paths')
    if len(list((root/'locks').glob('*json')))<9:raise RuntimeError('Missing controller locks')
    from clips import make as render_clips
    from report import make as render_report
    render_clips(root);render_report(root)
    files=set()
    for folder in ['models','routers','episodic','native','followers','locks','code','encoders','transfer','geometry','audit','breakdown','conditioning','predicates','adaptation','joint','joint_parity','figures','reward','sources','shuffles','clock_geometry','ema/models']:
        for p in (root/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.part','.mutex'):files.add(p)
    for f in ('design.json','projections.npz','text_clip.npz','tasks.json'):files.add(root/'data'/f)
    files.add(root/'index.html');files.add(root/'ema/filter.json')
    from bundle import write as package_report
    files.add(package_report(root))
    register=root/'evidence.sha256'
    lines=[sha(p)+'  '+str(p.relative_to(root)) for p in sorted(files)]
    tmp=register.with_suffix('.part');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(register)
    receipt=dict(evidence_sha256=sha(register),files=len(files),bytes=sum(p.stat().st_size for p in files),
                 native=summary['counts'],native_training=len(training),terminal_training=192,terminal_validation=60,
                 calibration_rollouts=len(list((root/'native/calibration').glob('*/*/*.npz'))),
                 diagnostic_replay_verified=sum(json.loads(p.read_text())['replay_exact'] for p in predicates),
                 diagnostic_replays=len(predicates))
    path=root/'archive_receipt.json';part=path.with_suffix('.part');part.write_text(json.dumps(receipt,indent=2));part.replace(path)
    print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    try:run(p.parse_args().root)
    except RuntimeError as e:
        print(str(e));raise SystemExit(3)
