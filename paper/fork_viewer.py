"""Build a self-contained visual ledger of every held-out physical timing fork."""
import argparse
import base64
from io import BytesIO
import json
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image


def thumbnail(array):
    buf = BytesIO()
    Image.fromarray(array).save(buf, format='JPEG', quality=82)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def write_view(rows, destination, description, splits):
    template = Path(__file__).with_name('fork_viewer.html').read_text()
    options = ''.join(f'<option value="{escape(k)}">{escape(label)}</option>' for k, label in splits)
    page = template.replace('{{DESCRIPTION}}', escape(description)).replace('{{SPLITS}}', options)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page.replace('/*ROWS*/[]', json.dumps(rows).replace('<', r'\u003c')))


def build_foundation(study, archive, destination, contact=False):
    root = study / ('contact_forks' if contact else 'foundation_outcomes')
    report_path = root / 'heads/paired.json'
    if not report_path.is_file():
        return 0
    report = json.loads(report_path.read_text())
    catalogue = archive/'frame_study_20261224/tasks.json'
    names = json.loads(catalogue.read_text()) if catalogue.exists() else {}
    splits = [('gate_heldout', 'Source suites · instructions held out from clock fitting'),
              ('motor_known_long', 'Long-horizon · instructions held out from clock fitting')]
    rows = []
    for split, _ in splits:
        cohort = report[split]
        totals = dict(geometry=0, free=0)
        for index, key in enumerate(cohort['keys']):
            with np.load(root/'pairs'/(key+'.npz'), allow_pickle=False) as z:
                if str(z['split']) != split or str(z['key']) != key:
                    raise ValueError('Evidence does not match the assigned outcome fork')
                reached = bool(str(z['digest']))
                end = int(z['base'])+6
                solved = z['success'].tolist()
                choices = {}
                for name in totals:
                    branch = cohort['decisions'][name+'_utility'][index]
                    choices[name] = ('early','late')[branch] if reached else 'finished before fork'
                    totals[name] += int(solved[branch])
                suite, task = str(z['suite']), int(z['task'])
                rows.append(dict(split=split, key=key, instruction=names.get(f'{suite}_{task}', f'LIBERO-{suite} task {task}'),
                                 frame=end, reached=reached, times=[end-8,end-4,end][:len(z['before'])],
                                 before=[thumbnail(a) for a in z['before']], ends=[thumbnail(a) for a in z['terminal']],
                                 solved=solved, steps=z['steps'].tolist(), calls=[len(z['cuts0']),len(z['cuts1'])], choices=choices))
                if contact:
                    rows[-1]['trigger']=str(z['trigger'])
                    rows[-1]['plan_base']=int(z['base'])
                    rows[-1]['first_change']=int(z['transition_index'])
                    rows[-1]['counterpart']='foundation-forks.html'
                elif (study/'contact_forks/heads/paired.json').is_file():
                    rows[-1]['counterpart']='gripper-forks.html'
        if any(totals[m] != cohort['arms'][m+'_utility']['success'] for m in totals):
            raise ValueError('Camera outcomes do not reproduce the locked policy selections')
    description = ('The released π0.5 motor begins each episode on a fixed eight-control clock. In one preassigned '
        '16-control block, one copy replans after six commands and the other after ten. Both spend two calls, then '
        'resume the original clock. The common camera frames end at the first decision. The last two frames show the '
        'actual outcome of each choice. Each trained selector saw only the common past. Episodes that finished '
        'before the planned intervention count in the totals.')
    if contact:
        description=('On the same physical starts as the original timing experiment, we target a block where the current '
                     'motor plan predicts the gripper command will change sign. Two copies replan after six and ten '
                     'commands respectively. If the motor has predicted no transition by control 96, we use that block. '
                     'Each copy then resumes fixed-eight timing. The task set and assigned starts are unchanged.')
    write_view(rows, destination, description, splits)
    return len(rows)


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
                                  times=[int(z['fork'])+v for v in (-10,-5,0)][:len(z['frames'])],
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
    description = ('At a preassigned instant in a LIBERO episode, we run two copies of the same controller from the '
                   'same simulator state. One opens its next movement token five controls later. The other waits '
                   'fifteen. Each uses two plans over the same twenty controls, then returns to a ten-control clock.')
    write_view(rows, destination, description, [('test', 'Held out from gate fitting'),
               ('novel_suite', 'Also held out from the base controller')])
    print(f'{len(rows)} verified held-out histories in {destination}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('destination', type=Path)
    args = cli.parse_args()
    build(args.root, args.destination)
