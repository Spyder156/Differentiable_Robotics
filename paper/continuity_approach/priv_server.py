"""Privileged diagnostic server. The frozen ACT still receives only its ordinary sensor inputs."""
from pathlib import Path
p=Path("/tmp/continuity_grip/code/server.py")
s=p.read_text()
needle="        recorder.record(obj['state'])"
extra="""
        obj['privileged_subject_pose']={recorder.names[i]:np.asarray(recorder.d.get_joint_qpos(recorder.joints[i])).copy() for i in recorder.terms}
"""
assert s.count(needle)==1
exec(compile(s.replace(needle,needle+extra),str(p),"exec"),{"__name__":"__main__"})
