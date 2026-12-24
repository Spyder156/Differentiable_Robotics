"""Materialize raw DINO and INERTIA histories for the four predeclared causal opportunities."""
import argparse
import json
from pathlib import Path
import time
from grasp_branch_features import BranchFeatures, extract


def run(root):
    encoder=BranchFeatures()
    seen=set()
    while True:
        paths=[]
        for split in ['validation','test']:
            manifest=root/(split+'.jsonl')
            if manifest.exists():
                paths.extend(root/json.loads(line)['path'] for line in manifest.read_text().splitlines() if line)
        pending=[p for p in paths if p not in seen]
        if pending:
            extract(pending,root/'features',encoder)
            seen.update(pending)
            print('Ready',len(seen),'of 640',flush=True)
        if len(seen)==640:break
        time.sleep(2)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
