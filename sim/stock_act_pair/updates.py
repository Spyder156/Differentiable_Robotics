"""Refresh the shared reader whenever another complete matched arm arrives."""
import json,time
from pathlib import Path
from report import write
from motion_audit import run
from data import dump
r=Path('/media/raghav/HardDrive1/ActionTokenisation/stock_act_pair')
last=None
while True:
    shape=tuple(sorted((p.name,len(list(p.glob('*.json')))//16) for p in (r/'native').glob('*') if p.is_dir()))
    if last!=shape or (r/'verified.json').exists():
        try:
            write(r);run(r);last=shape
        except Exception as e:print(type(e).__name__,str(e),flush=True)
    if (r/'worker/retired.json').exists():break
    time.sleep(90)
