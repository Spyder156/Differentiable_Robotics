"""Record native task clauses as post-episode diagnostics without entering policy observations."""
from pathlib import Path
p=Path('/workspace/aktok/dec29_path_actor/code/sim_server.py')
s=p.read_text()
changes={
'        initial = free_objects(env.env) if os.environ.get("GRIP_PAIRS") else {}':'''        episode_goals = env.env.parsed_problem["goal_state"]
        def components():
            return [bool(env.env._eval_predicate(clause)) for clause in episode_goals]
        episode_components = [components()]
        initial = free_objects(env.env) if os.environ.get("GRIP_PAIRS") else {}''',
'    elif m["cmd"] == "fingerprint":':'''    elif m["cmd"] == "finished_components":
        send(conn, dict(labels=episode_goals, history=episode_components))
    elif m["cmd"] == "fingerprint":''',
'        send(conn, dict(img=img, wrist=wrist, state=state, done=bool(done), success=bool(done)))':'''        episode_components.append(components())
        send(conn, dict(img=img, wrist=wrist, state=state, done=bool(done), success=bool(done)))'''
}
for a,b in changes.items():
    if s.count(a)!=1:raise ValueError('Unexpected native trace interface')
    s=s.replace(a,b)
exec(compile(s,str(p),'exec'))
