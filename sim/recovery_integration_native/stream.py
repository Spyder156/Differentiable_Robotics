"""Overlap compressed HDD transfer with simulation, with two bounded immutable records in flight."""
from queue import Queue
from threading import Thread
from driver import save as write_record

_pending=Queue(maxsize=2)
_writer=None
_errors=[]

def _drain():
    while True:
        item=_pending.get()
        try:
            if item is None:return
            if not _errors:write_record(*item)
        except BaseException as e:
            _errors.append(e)
        finally:_pending.task_done()

def save(name,values):
    global _writer
    if _errors:raise RuntimeError("HDD stream failed") from _errors[0]
    if _writer is None:
        _writer=Thread(target=_drain,name="verified-hdd-stream",daemon=True);_writer.start()
    _pending.put((name,values))

def finish():
    if _writer is not None:
        _pending.put(None);_pending.join();_writer.join()
    if _errors:raise RuntimeError("HDD stream failed") from _errors[0]
