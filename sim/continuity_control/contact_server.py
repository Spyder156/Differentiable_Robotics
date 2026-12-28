"""Instrument a private copy of the canonical simulator with passive fingertip observations."""
import os
from pathlib import Path

def measurements(native,initial):
    model=native.sim.model;data=native.sim.data
    left=right=False
    pairs=[]
    for c in data.contact[:data.ncon]:
        a=model.geom_id2name(c.geom1) or '';b=model.geom_id2name(c.geom2) or ''
        for finger,other in ((a,b),(b,a)):
            label=finger.lower()
            if 'gripper' not in label or ('finger' not in label and 'pad' not in label):continue
            if 'robot0' in other or 'gripper' in other:continue
            left|=finger in native.robots[0].gripper.important_geoms['left_finger'];right|=finger in native.robots[0].gripper.important_geoms['right_finger']
            pairs.append((finger,other))
    heights=[]
    for name,(joint,pose)in initial.items():
        q=data.get_joint_qpos(joint);heights.append(float(q[2]-pose[2]))
    return dict(touch=bool(pairs),left=bool(left),right=bool(right),pairs=pairs,height=max(heights+[0.0]))

def launch(path):
    src=Path(path).read_text()
    needle='bench = benchmark.get_benchmark_dict()'
    implant="""original_send=send
def send(conn, obj):
    if isinstance(obj,dict) and 'img' in obj and 'state' in obj:
        obj['tactile_audit']=measurements(env.env,initial)
    return original_send(conn,obj)
"""
    assert src.count(needle)==1 and src.count('free_objects(env.env) if os.environ.get("GRIP_PAIRS") else {}')==1
    src=src.replace('free_objects(env.env) if os.environ.get("GRIP_PAIRS") else {}','free_objects(env.env)').replace(needle,implant+needle)
    exec(compile(src,str(path),'exec'),dict(__name__='__main__',measurements=measurements))
if __name__=='__main__':launch(os.environ['BASE_SIM_SERVER'])
