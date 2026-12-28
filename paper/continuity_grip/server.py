"""Collect per-tick ground truth privately, sharing it only after episode termination."""
import sys
from pathlib import Path
# Import the native read-only recorder while explicitly selecting its established simulator source.
sys.argv=[sys.argv[0],"/tmp/continuity_acquisition"]
sys.path.insert(0,"/tmp/continuity_acquisition")
from native_probe import Recorder
base=Path("/tmp/continuity_acquisition/sim_server.py")
text=base.read_text()
needle="bench = benchmark.get_benchmark_dict()"
inject="""base_send=send
recorder=None
def send(conn,obj):
    global recorder
    if isinstance(obj,dict) and 'img' in obj and 'state' in obj:
        if m['cmd']=='reset':
            recorder=Recorder(env)
        recorder.record(obj['state'])
    return base_send(conn,obj)
"""
hook='    elif m["cmd"] == "fingerprint":'
opcode="""    elif m["cmd"] == "end_metrics":
        send(conn,dict(fields={k:np.asarray(v) for k,v in recorder.data.items()},objects=recorder.names,
             terminals=recorder.terms,receivers=recorder.receivers,fixtures=recorder.fixed_names,goals=recorder.native_goals))
"""
assert text.count(needle)==text.count(hook)==1
exec(compile(text.replace(needle,inject+needle).replace(hook,opcode+hook),str(base),"exec"),dict(__name__="__main__",Recorder=Recorder))
