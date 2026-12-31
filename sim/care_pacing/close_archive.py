"""Keep the HDD delivery independent of any interactive or remote simulator session."""
from pathlib import Path
import subprocess
import sys
import time
from extensions import EXT
from register import ROOT,FORK

HERE=Path(__file__).resolve().parent


def wait_for(*paths):
    while not all(p.is_file()for p in paths):time.sleep(20)


def local(script,*args):
    subprocess.run([sys.executable,str(HERE/script),*map(str,args)],check=True)


if __name__=='__main__':
    wait_for(ROOT/'weights_lock.json')
    local('reproduce.py','--source',FORK)
    wait_for(ROOT/'primary_native.json')
    local('lineage.py')
    wait_for(EXT/'report.json',ROOT/'reader_verified.json',ROOT/'heldout_single_event.json',ROOT/'live_seed33.json')
    local('finish.py')
