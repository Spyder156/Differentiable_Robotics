"""Native benchmark intervention, hidden from the policy and revealed only after termination."""
import os
import sys
from pathlib import Path
import numpy as np

base=Path(os.environ["BASE_SIM_SERVER"])
sys.path.insert(0,str(base.parent))
sys.argv=[sys.argv[0],str(base.parent)]
from native_probe import Recorder

src=base.read_text()
needle="bench = benchmark.get_benchmark_dict()"
inject='''original_send=send
recorder=None
dy=None
moved=None
age=0
def send(conn,obj):
    global recorder, dy, moved, age
    if isinstance(obj,dict) and "img" in obj and "state" in obj:
        if m["cmd"]=="reset":
            recorder=Recorder(env);dy=None;moved=None;age=0
        elif m["cmd"]=="step":
            age+=1
        recorder.record(obj['state'])
        if age==23 and moved is not None:
            moved["measured_next"]=recorder.data["pos"][-1][recorder.terms[0]].tolist()
    return original_send(conn,obj)
'''
hook='    elif m["cmd"] == "fingerprint":'
request='''    elif m["cmd"]=="set_shift":
        assert age==0 and len(recorder.terms)==1 and m["dy"] in (-.03,.03)
        dy=float(m["dy"]);send(conn,True)
    elif m["cmd"]=="shift_receipt":
        send(conn,moved)
    elif m["cmd"]=="end_metrics":
        send(conn,dict(fields={k:np.asarray(v) for k,v in recorder.data.items()},objects=recorder.names,
             terminals=recorder.terms,receivers=recorder.receivers,fixtures=recorder.fixed_names,goals=recorder.native_goals))
'''
step='    elif m["cmd"] == "step":\n'
edit='''        if age==22:
            assert dy in (-.03,.03) and moved is None
            index=recorder.terms[0];joint=recorder.joints[index]
            pose=np.asarray(env.sim.data.get_joint_qpos(joint)).copy();new=pose.copy();new[1]+=dy
            motion=np.asarray(env.sim.data.get_joint_qvel(joint)).copy()
            env.sim.data.set_joint_qpos(joint,new);env.sim.forward()
            actual=np.asarray(env.sim.data.get_joint_qpos(joint)).copy()
            after_vel=np.asarray(env.sim.data.get_joint_qvel(joint)).copy()
            assert np.allclose(actual-new,0,atol=1e-10) and np.array_equal(motion,after_vel)
            moved=dict(preaction_tick=age,first_changed_observation=age+1,dy=dy,target=recorder.names[index],
                       before=pose[:3].tolist(),immediately_after=actual[:3].tolist(),
                       pose_rotation_unchanged=bool(np.array_equal(pose[3:],actual[3:])),
                       velocity_unchanged=bool(np.array_equal(motion,after_vel)),
                       touching_before=bool(np.asarray(recorder.data["finger"][-1])[index].any()),
                       grasp_before=bool(np.asarray(recorder.data["grasp"][-1])[index]))
'''
for key in (needle,hook,step):assert src.count(key)==1
src=src.replace(needle,inject+needle).replace(hook,request+hook).replace(step,step+edit)
exec(compile(src,str(base),"exec"),dict(__name__="__main__",Recorder=Recorder))
