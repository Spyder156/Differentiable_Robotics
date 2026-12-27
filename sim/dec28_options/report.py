"""Strictly pair the feedback-token interventions on identical native starts."""
import argparse
import json
from pathlib import Path
import sys

repo=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(repo/'sim/dec28_segmental'))
from report import native


def run(root):
    if not (root/'native_0.complete').is_file() or not (root/'native_1.complete').is_file():return
    if (root/'summary.json').is_file():return
    n=native(root/'native',480)
    if not n:raise ValueError('Incomplete native options')
    receipts=[json.loads(p.read_text()) for p in root.glob('*_parity_*.json')]
    assert len(receipts)==24 and all(r['identical_cut_ticks'] for r in receipts)
    out=dict(native=n,pairs_per_arm=48,unique_starts=16,parity_max=max(r['max_standardized_command_difference'] for r in receipts),
             design='Jointly trained high-level latent token and low-level action head. Four high-level decisions per full 32 native controls. The motor reads the latest vision and robot feedback on every control tick. Three seeds reuse the same fresh initial states.')
    tmp=root/'summary.part';tmp.write_text(json.dumps(out,indent=1,allow_nan=False));tmp.replace(root/'summary.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
