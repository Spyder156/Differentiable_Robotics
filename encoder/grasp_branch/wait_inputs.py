"""Wait for the published split manifest and all aligned feature files."""
import argparse
from pathlib import Path
import time

from data import read_manifest


def ready(root, split, count):
    path=root/'dataset'/f'{split}.jsonl'
    if not path.exists():
        return False
    rows=read_manifest(path)
    return len(rows)==count and all((root/'features'/Path(r['path']).name).is_file() for r in rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('split');p.add_argument('count',type=int)
    a=p.parse_args()
    while not ready(a.root,a.split,a.count):
        time.sleep(8)
    print(a.split,a.count,'published histories with features',flush=True)
