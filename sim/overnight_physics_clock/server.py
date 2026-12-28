"""Add repeatable external force and evaluator-side sensors to the public robot simulator."""
from pathlib import Path
src=Path('/workspace/dec28/clock/code/server.py').read_text()
anchor='        initial = free_objects(env.env) if os.environ.get("GRIP_PAIRS") else {}'
step='        send(conn, dict(img=img, wrist=wrist, state=state, done=bool(done), success=bool(done)))'
finger='    elif m["cmd"] == "fingerprint":'
assert all(src.count(k)==1 for k in (anchor,step,finger))
src=src.replace(anchor,'''        clauses=env.env.parsed_problem['goal_state']
        def component_state():return [bool(env.env._eval_predicate(c)) for c in clauses]
        component_log=[component_state()]
'''+anchor)
src=src.replace(step,'        component_log.append(component_state())\n'+step)
src=src.replace(finger,'''    elif m["cmd"]=="finished_components":
        send(conn,dict(labels=clauses,history=component_log))
    elif m["cmd"]=="control_frequency":
        send(conn,float(env.env.control_freq))
    elif m["cmd"] in ("force_target","read_target"):
        from world import target
        name,joint,pose=target(env.env)
        bid=env.sim.model.body_name2id(env.env.objects_dict[name].root_body)
        mass=float(env.sim.model.body_subtreemass[bid])
        if m["cmd"]=="force_target":
            env.sim.data.xfrc_applied[bid,:3]=mass*np.asarray(m["acceleration"])
        send(conn,dict(name=name,position=pose[:3].tolist(),mass=mass))
'''+finger)
exec(compile(src,'robot_server.py','exec'))
