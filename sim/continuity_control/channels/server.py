"""Attach a read-only native recorder, accessible only via the terminal query."""
from pathlib import Path
import os
import sys

code = Path(__file__).resolve().parent
base = Path(os.environ["BASE_SIM_SERVER"])
sys.path.insert(0, str(code))
sys.argv = [sys.argv[0], str(base.parent)]
from native_probe import Recorder

src = base.read_text()
needle = "bench = benchmark.get_benchmark_dict()"
inject = """original_send=send
recorder=None
def send(conn, obj):
    global recorder
    if isinstance(obj,dict) and 'img' in obj and 'state' in obj:
        if m['cmd']=='reset':
            recorder=Recorder(env)
        recorder.record(obj['state'])
    return original_send(conn,obj)
"""
hook = '    elif m["cmd"] == "fingerprint":'
request = """    elif m["cmd"] == "end_metrics":
        send(conn,dict(fields={k:np.asarray(v) for k,v in recorder.data.items()},objects=recorder.names,
             terminals=recorder.terms,receivers=recorder.receivers,fixtures=recorder.fixed_names,goals=recorder.native_goals))
"""
assert src.count(needle) == src.count(hook) == 1
exec(compile(src.replace(needle, inject + needle).replace(hook, request + hook),
             str(base), "exec"), dict(__name__="__main__", Recorder=Recorder))
