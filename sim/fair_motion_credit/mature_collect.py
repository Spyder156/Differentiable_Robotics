"""Retain source-only rate tapes while executing the previously validated native fork unchanged."""
import argparse
from pathlib import Path
import numpy as np
import onpolicy_collect as source

physical_fork=source.fork


def fork(case,arm,motor,clocks,lock):
    trajectory=physical_fork(case,arm,motor,clocks,lock)
    request=next(trajectory)
    rate=case['capture_rate'] and arm=='now'
    front=[];wrist=[];language=None
    while True:
        reply=yield request
        if rate and request[0] in ('reset','step'):
            front.append(source.resize_rgb(reply['img']))
            wrist.append(source.resize_rgb(reply['wrist']))
            if language is None:
                language=motor.language[motor.names[source.clean(reply['task'])]]
        try:
            request=trajectory.send(reply)
        except StopIteration as finished:
            tape=finished.value
            if rate:
                n=len(tape['a'])
                assert len(front)==len(wrist)==n+1
                tape.update(tape_front=np.stack(front[:n]),tape_wrist=np.stack(wrist[:n]),tape_language=language)
            return tape


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--width',type=int,required=True);p.add_argument('--port',type=int,required=True)
    source.fork=fork
    source.main(p.parse_args())
