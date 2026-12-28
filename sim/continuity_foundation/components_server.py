"""Instrument the existing released-motor simulator without modifying its observation surface."""
from pathlib import Path
p=Path('/workspace/dec28/clock/code/server.py')
s=p.read_text()
anchor='        initial = free_objects(env.env) if os.environ.get("GRIP_PAIRS") else {}'
replacement='''        clauses = env.env.parsed_problem["goal_state"]
        def components():
            return [bool(env.env._eval_predicate(c)) for c in clauses]
        history = [components()]
'''
step='        send(conn, dict(img=img, wrist=wrist, state=state, done=bool(done), success=bool(done)))'
finger='    elif m["cmd"] == "fingerprint":'
assert all(s.count(k)==1 for k in (anchor,step,finger))
s=s.replace(anchor,replacement+anchor).replace(step,'        history.append(components())\n'+step).replace(finger,'    elif m["cmd"] == "finished_components":\n        send(conn,dict(labels=clauses,history=history))\n'+finger)
exec(compile(s,str(p),'exec'))
