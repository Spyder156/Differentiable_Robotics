"""Refresh the independent read-only score and offline viewer while native data arrive."""
import argparse
import time
from pathlib import Path
from score import summarize
from viewer import build
from lineage import summarize as lineage
from event_alignment import summarize as events
from seal import main as seal

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--until",type=float,required=True)
    args=p.parse_args()
    while True:
        if (args.root/"transfer.jsonl").exists():
            summarize(args.root)
            build(args.root)
            lineage(args.root)
            events(args.root)
            seal(args.root, False)
        if time.time()>=args.until:
            break
        time.sleep(40)
