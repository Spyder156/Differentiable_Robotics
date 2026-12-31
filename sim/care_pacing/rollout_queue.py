"""Resume enrolled cohorts in priority order without storing native archives on the worker."""
import os
from pathlib import Path
import subprocess
import sys
import time
from register import ROOT
from extensions import EXT
HERE=Path(__file__).resolve().parent


def wait(path):
    while not path.is_file():time.sleep(12)


def execute(*args):
    subprocess.run([sys.executable,*[str(x)for x in args]],check=True)


def native(tag):
    for attempt in range(5):
        try:execute(HERE/'run.py',tag,'--width',str(max(2,4-attempt//2)),'--port','27950');return
        except subprocess.CalledProcessError:
            if attempt==4:raise
            time.sleep(12)


if __name__=='__main__':
    wait(ROOT/'constant/collected.json');wait(ROOT/'weights_lock.json')
    native('learned')
    execute(HERE/'audit.py','reference','constant','learned','--out','primary_native')
    execute(HERE/'iteration.py','donor')
    native('donor')
    native('on_source');native('on_validation')
    if not(EXT/'second_lock.json').is_file():execute(HERE/'iteration.py','fit')
    native('on_test')
