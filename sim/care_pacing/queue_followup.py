"""Run the separate queue correction after the preceding registered physical studies release."""
import os
from pathlib import Path
import subprocess
import sys
import time
from queue_protocol import QROOT
from extensions import EXT
from register import ROOT,seal,sha
from rollout_queue import execute,wait
from queue_report import audit
HERE=Path(__file__).resolve().parent


def native(stage):
    for i in range(4):
        try:execute(HERE/'queue_run.py',stage,'--width',str(max(2,4-i//2)));break
        except subprocess.CalledProcessError:
            if i==3:raise
            time.sleep(8)
    return audit(stage)

if __name__=='__main__':
    wait(EXT/'on_test/collected.json')
    parts={}
    for stage in ('shadow','train','validation'):
        native(stage);parts[stage]=sha(QROOT/stage/'verified.json')
    execute(HERE/'queue_fit.py');native('test');parts['test']=sha(QROOT/'test/verified.json')
    seal(QROOT/'verified.json',dict(physical_episodes=624,parts=parts,weights=sha(QROOT/'second.pt'),weight_lock=sha(QROOT/'second_lock.json'),protocol=sha(QROOT/'protocol.json')))
