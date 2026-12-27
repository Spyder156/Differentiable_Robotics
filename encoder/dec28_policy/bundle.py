"""Create a compact offline report with auditable tables and independent native protocol documents."""
from pathlib import Path
import zipfile


def write(root):
    target=root/'motor-study.zip';part=target.with_suffix('.part')
    docs=('PROTOCOL.md','FOLLOWER.md','BREAKDOWN.md','JOINT.md','REWARD.md','REWARD_PAIRING.md','ADAPTATION.md','EMA.md')
    files=[root/'index.html',*(root/'code'/f for f in docs),*(root/'figures').glob('pipeline.*'),
           *(root/'audit').glob('*.json'),root/'transfer/protocol.json',root/'sources/runtime.json',root/'sources/feature_hashes.json',root/'ema/filter.json']
    files.extend((root/'figures/clips').glob('*'))
    files.extend((root/'reward').glob('clock_pairs_*.json'))
    files.extend((root/'reward').glob('numeric_*.json'))
    for folder in ('joint_parity','conditioning','adaptation','episodic','models','routers','followers','joint','reward/models','shuffles','clock_geometry','ema/models'):
        files.extend((root/folder).glob('*.json'))
    readme=(
        'Open index.html in a browser after extracting the zip. The native camera pairs, timelines, spatial feature images '
        'and rotatable 3-D trajectories work offline.\n\n'
        'audit/summary.json contains complete paired endpoints and intervals, audit/trials.json contains per-case '
        'success and start fingerprints, and audit/forks.json records the first timing disagreement and any earlier '
        'action discrepancy. Source training, reward collection and causal assumptions are documented in code/*.md. '
        'Individual native action, state and camera files stay in the full evidence archive; each viewer trace gives '
        'its relative archive path.\n')
    with zipfile.ZipFile(part,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('READ_ME.txt',readme)
        for path in sorted(set(files)):z.write(path,path.relative_to(root))
    part.replace(target);return target
