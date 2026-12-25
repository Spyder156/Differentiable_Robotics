"""Run the prospectively registered pixel-to-clock controllers on the frozen public motor."""
import argparse
from pathlib import Path

from motor_runner import evaluate
from pixel_clock_model import Scheduler, load_heads


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('official', type=Path)
    p.add_argument('socket')
    p.add_argument('--port', type=int, default=17966)
    a = p.parse_args()
    evaluate(a.root, a.official, a.socket, a.port, loader=load_heads,
             scheduler=Scheduler, head_source='pixel_clock_model.py')
