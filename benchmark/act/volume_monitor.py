"""Verify the additional terminal-experience study once all raw files reach the HDD."""
import argparse
from pathlib import Path
import time
import traceback

from benchmark.act.volume_score import read, verify


def watch(root):
    folder=root/"volume"
    while not (folder/"verified.json").is_file():
        done=folder/"native_complete.json"
        if done.is_file():
            status=read(done)["status"]
            ready=status=="skipped" or (
                sum(1 for _ in (folder/"runs").glob("*/*/*/*.npz"))==3040 and
                sum(1 for _ in (folder/"updates").glob("*/*.pt"))==320 and
                sum(1 for _ in (folder/"models").glob("*.pt"))==4)
            if ready:
                try:
                    verify(root)
                    break
                except (OSError, ValueError, KeyError):
                    traceback.print_exc()
        if (root/"worker/retired.json").is_file():
            break
        time.sleep(45)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("act_root",type=Path)
    watch(p.parse_args().act_root)
