"""Register the source-only visual timing comparison."""
import argparse
from pathlib import Path
from cohorts import store

PAIRS=[(src,mode) for src in ('metric','pca') for mode in ('geometry','free')]


def cohorts(root):
    folder=root/'protocol/metric';folder.mkdir(exist_ok=True,parents=True)
    rows=[dict(suite=s,task=t,init=i,split='test',task_exposure='heldout_instruction' if s=='10' else 'training_instruction')
          for i in (6,32) for s in ('spatial','object','goal','10') for t in (0,4)]
    store(folder/'test.jsonl',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/workspace/aktok/multichunk'));cohorts(p.parse_args().root)
