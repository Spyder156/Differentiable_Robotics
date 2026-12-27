"""Instrument only post-hoc action replay in the original native server."""
from pathlib import Path
base=Path('/dev/shm/dec28_corrective/code/sim_server.py')
s=base.read_text()
anchors={
'        observed = hashlib.sha256()':'''        object_initial = free_objects(native)
        objects = {name: dict(first_grasp=None, first_held_lift=None, peak_rise=0., peak_held_rise=0.) for name in object_initial}
        goal_objects = [str(clause[1]) for clause in goals if len(clause)>1]
        observed = hashlib.sha256()''',
'            flags.append([bool(native._eval_predicate(clause)) for clause in goals])':'''            tick=len(flags)
            for name,(joint,original) in object_initial.items():
                z=float(native.sim.data.get_joint_qpos(joint)[2]-original[2])
                row=objects[name]
                row['peak_rise']=max(row['peak_rise'],z)
                if native._check_grasp(native.robots[0].gripper,native.objects_dict[name]):
                    if row['first_grasp'] is None:row['first_grasp']=tick
                    row['peak_held_rise']=max(row['peak_held_rise'],z)
                    if z>=.025 and row['first_held_lift'] is None:row['first_held_lift']=tick
            flags.append([bool(native._eval_predicate(clause)) for clause in goals])''',
'send(conn, dict(goals=goals, flags=flags, done=bool(done), q_digest=observed.hexdigest(),':'send(conn, dict(goals=goals, goal_objects=goal_objects, objects=objects, flags=flags, done=bool(done), q_digest=observed.hexdigest(),'}
for old,new in anchors.items():
    if s.count(old)!=1:raise ValueError('Unexpected replay-server source')
    s=s.replace(old,new)
exec(compile(s,str(base),'exec'))
