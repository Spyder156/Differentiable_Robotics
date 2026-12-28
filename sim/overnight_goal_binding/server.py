"""Run the native simulator until either declared destination is reached."""
import json
import os
from pathlib import Path

root = Path(os.environ["CROSSED_GOAL_ROOT"])
spec = json.loads((root / "goals/protocol.json").read_text())
by_origin = {}
for alternatives in spec["pairs"].values():
    clauses = [["on", r[3], r[4]] for r in alternatives]
    for j, r in enumerate(alternatives):
        by_origin[r[0]] = (j, clauses)

base = Path(os.environ["BASE_SIM_SERVER"])
src = base.read_text()
attach = "bench = benchmark.get_benchmark_dict()"
branch = '    elif m["cmd"] == "fingerprint":'
hook = """base_send = send
flag_log = []
def send(conn, message):
    global flag_log
    if isinstance(message, dict) and 'state' in message and 'img' in message:
        idx, candidates = by_origin[cur[1]]
        official = env.env.parsed_problem['goal_state']
        assert list(official[0]) == candidates[idx] and len(official) == 1
        flags = [bool(env.env._eval_predicate(clause)) for clause in candidates]
        if m['cmd'] == 'reset':
            assert not any(flags)
            flag_log = [flags]
        elif m['cmd'] == 'step':
            assert bool(message['done']) == flags[idx]
            flag_log.append(flags)
            message['done'] = any(flags)
            message['success'] = any(flags)
    return base_send(conn,message)
"""
record = """    elif m["cmd"] == "destination_record":
        send(conn,dict(flags=flag_log, clauses=by_origin[cur[1]][1]))
"""
assert src.count(attach) == 1 and src.count(branch) == 1
exec(compile(src.replace(attach, hook + attach).replace(branch, record + branch),str(base),"exec"),
     dict(__name__="__main__", by_origin=by_origin))

