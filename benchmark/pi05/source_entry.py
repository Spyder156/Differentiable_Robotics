"""Measure each source invocation inside the exclusive device lease, including failures."""
import json
import os
from pathlib import Path
import runpy
import sys
import time


def save(path, record):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(record,indent=2)+'\n')
    tmp.replace(path)


def run():
    arm=sys.argv[1]
    rung=int(sys.argv[2])
    root=Path(os.environ['FULL_PI_ROOT'])
    folder=root/'return_evidence'/arm/f'step{rung:06d}/attempts'
    folder.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    key=f'{time.time_ns()}_{os.getpid()}'
    record=dict(start_epoch=time.time(),arm=arm,rung=rung,pid=os.getpid())
    save(folder/(key+'.started.json'),record)
    os.environ['SOURCE_EXCLUSIVE_START']=str(started)
    try:
        runpy.run_path(str(Path(__file__).with_name('source_fit.py')),run_name='__main__')
    except BaseException as exc:
        record.update(success=False,error=type(exc).__name__+' '+str(exc))
        raise
    else:
        record['success']=True
    finally:
        record.update(end_epoch=time.time(),exclusive_device_wall_seconds=time.monotonic()-started)
        save(folder/(key+'.finished.json'),record)


if __name__=='__main__':
    run()
