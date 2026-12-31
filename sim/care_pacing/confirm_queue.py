"""Keep the newer fixed10 confirmation behind all enrolled queue-correction physics."""
import subprocess
import time
from pathlib import Path
from queue_protocol import QROOT
from rollout_queue import execute,wait
HERE=Path(__file__).resolve().parent

if __name__=='__main__':
    wait(QROOT/'test/collected.json')
    for tag in ('stock','repeat'):
        for i in range(4):
            try:execute(HERE/'queue_run.py',tag,'--width',str(max(2,4-i//2)));break
            except subprocess.CalledProcessError:
                if i==3:raise
                time.sleep(10)
        execute(HERE/'confirm_report.py',tag)
    execute(HERE/'confirm_report.py','reader')
