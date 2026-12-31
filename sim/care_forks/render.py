"""Render reached and unreached physical cases as each validated cohort is released."""
from pathlib import Path
import time
from viewer import make,ROOT

if __name__=='__main__':
    for s in ('fit','validation','test'):
        while not (ROOT/s/'release/verified.json').exists():time.sleep(30)
        make(s)
