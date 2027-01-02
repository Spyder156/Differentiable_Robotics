"""Refresh CPU-only terminal-credit reports as each independently mirrored group arrives."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import traceback

import credit_audit
import credit_figure
import finish_training
import replay_credit


def inputs(root):
    """Avoid re-reading large immutable arrays on each polling tick."""
    supervised=tuple(sorted(str(p) for p in (root/'outputs').glob('*/step*/receipt.json')))
    evidence=root/'return_evidence'
    files=[]
    for update in sorted(evidence.glob('*/step*/batch*/update.json')):
        row=json.loads(update.read_text())['source_cases'][0]
        first=update.parent/row
        n=sum(1 for _ in update.parent.glob('*.summary.npz'))
        files.append((str(update),n,first.with_suffix('.npz').is_file(),(update.parent/'after.npz').is_file()))
    signed=tuple(sorted(str(p) for p in evidence.glob('*/step*/verified.json')))
    journals=tuple((str(p),p.stat().st_size) for p in sorted((root/'outputs').glob('*/run_*.jsonl')))
    return supervised,files,signed,journals


def run(root):
    dest=root/'benchmark'
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'credit_monitor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=None
    while True:
        retired=(root/'worker/retired.json').is_file()
        try:
            current=inputs(root)
            if current!=previous or retired:
                findings=credit_audit.audit(root)
                replay=replay_credit.audit(root)
                credit_figure.render(root)
                previous=current
                status=dict(checked_epoch=time.time(),supervised=len(findings['supervised']),
                            complete_return_tranches=len(findings['return_updates']),independent_replay_groups=len(replay))
                print(json.dumps(status),flush=True)
            else:
                status=None
            finish_training.verify(root)
        except Exception:
            status=dict(checked_epoch=time.time(),error=traceback.format_exc())
            print(status['error'],flush=True)
        if status is not None:
            temp=dest/'credit_monitor.partial'
            temp.write_text(json.dumps(status,indent=2)+'\n')
            temp.replace(dest/'credit_monitor.json')
        if retired:
            return
        time.sleep(90)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
