"""Archive both primary and secondary reports when their own recorded cohorts close."""
from pathlib import Path
import subprocess
import sys
import time
from extensions import EXT
from register import ROOT

HERE=Path(__file__).resolve().parent
for marker,script in [(ROOT/'primary_native.json','report.py'),(EXT/'on_test/collected.json','extra_report.py')]:
    while not marker.is_file():time.sleep(20)
    subprocess.run([sys.executable,str(HERE/script)],check=True)
