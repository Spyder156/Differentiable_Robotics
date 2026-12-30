"""Index every scored robot episode by instruction, with its actual front and wrist streams."""
import argparse
import json
from pathlib import Path

import numpy as np

from statistics import arm


def build(root):
    tables={}
    names={}
    for summary in sorted(root.rglob('scores.json')):
        doc=json.loads(summary.read_text())
        if 'cases' not in doc:
            continue
        stage=str(summary.parent.relative_to(root))
        for row in doc['cases']:
            suite,num=row['id'].split('_')[:2]
            task=f'{suite} / {int(num[1:])}'
            if task not in names:
                with np.load(summary.parent/row['path']) as tape:
                    names[task]=str(tape['task_name']).replace('_',' ')
            mode,seed,clock=arm(row['tag'])
            tables.setdefault(stage,[]).append([task,row['id'],row['tag'],seed,mode,clock,row['success'],
                                               row['calls'],row['steps'],row['grasp'],row['lift']])
    data=json.dumps(dict(tables=tables,names=names),separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    viewer=root/'reader'/'tasks.html'
    draft=viewer.with_suffix('.part')
    draft.write_text(Path(__file__).with_name('task_table.html').read_text().replace('/* DATA */',data))
    draft.replace(viewer)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
