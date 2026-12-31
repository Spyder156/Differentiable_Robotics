"""Same recorded per-case ordinal pulse tape, with a wall-index motor and nominal jaw."""
import argparse
from pathlib import Path
import json
import numpy as np
import native
import onpolicy_collect as runner
from amplitude import advance_amplitude


class Tape:
    def __init__(self,choices):self.choices=choices;self.ordinal=0
    def predict(self,ignored):
        c=self.choices[self.ordinal%len(self.choices)];self.ordinal+=1
        return c,np.eye(3,dtype=np.float32)[c]


def episode(case,arm,motor,clocks,lock):
    key=case['id'];native.HEADS[key]=Tape(tapes[key]['tape'])
    try:row=yield from native.rollout(case,'fixed-'+key,motor,clocks,lock)
    finally:native.HEADS.pop(key,None)
    row.update(arm=arm,stage='within_tick_amplitude',source_tape_sha=tapes[key]['sha256'])
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','parent','heads','tapes'):p.add_argument('--'+k,type=Path,required=k!='heads')
    p.add_argument('--stage',required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--width',type=int,required=True)
    a=p.parse_args();tapes=json.loads(a.tapes.read_text());native.advance=advance_amplitude;runner.fork=episode;runner.main(a)
