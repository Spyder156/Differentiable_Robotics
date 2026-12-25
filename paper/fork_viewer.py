"""Build a self-contained visual ledger of every held-out physical timing fork."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


def thumbnail(array):
    buf = BytesIO()
    Image.fromarray(array).save(buf, format='JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def build(root, destination):
    report = json.loads((root / 'comparison.json').read_text())
    rows = []
    for split in ('test', 'novel_suite'):
        decisions = json.loads((root / 'models' / f'{split}_decisions.json').read_text())
        group = []
        for path in sorted((root / 'results').glob('*.npz')):
            with np.load(path, allow_pickle=False) as z:
                if str(z['split']) != split:
                    continue
                reached = bool(z['reached'])
                choices = {k: ('early' if v[path.stem] else 'late') if reached else 'finished before fork'
                           for k, v in decisions.items()}
                group.append(dict(split=split, key=path.stem, instruction=str(z['instruction']),
                                  start=int(z['init']), frame=int(z['fork']), reached=reached,
                                  before=[thumbnail(a) for a in z['frames']], ends=[thumbnail(a) for a in z['terminal']],
                                  solved=z['success'].tolist(), steps=z['steps'].tolist(),
                                  calls=z['planner_calls'].tolist(), choices=choices))
        check = report[split]
        if len(group) != check['n']:
            raise ValueError('Incomplete held-out archive')
        for label in decisions:
            successes = sum(r['solved'][0 if r['choices'][label] == 'early' else 1] for r in group)
            if successes != check['success'][label]:
                raise ValueError('Visual ledger disagrees with the locked analysis')
        rows.extend(group)
    template = (Path(__file__).parent / 'fork_viewer.html').read_text()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace('/*ROWS*/[]', json.dumps(rows).replace('<',r'\u003c')))
    print(f'{len(rows)} verified held-out histories in {destination}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('destination', type=Path)
    args = cli.parse_args()
    build(args.root, args.destination)
