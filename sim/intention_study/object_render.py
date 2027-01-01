"""Build a recording-only simulator with two matched RGB views of a held object."""
from pathlib import Path
import sys


def paired_views(native, initial, contains=""):
    import numpy as np
    from robosuite import macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
    step = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]

    def render():
        views = []
        for camera in ("agentview", "robot0_eye_in_hand"):
            frame = native.sim.render(camera_name=camera, width=256, height=256)
            views.append(np.ascontiguousarray(frame[::step][::-1, ::-1]))
        return np.stack(views)

    for name, (joint, pose) in sorted(initial.items()):
        if contains not in name:
            continue
        live = np.asarray(native.sim.data.get_joint_qpos(joint)).copy()
        rise = live[2] - pose[2]
        if rise < .025 or not native._check_grasp(native.robots[0].gripper, native.objects_dict[name]):
            continue
        # This terminal photograph is never followed by another physical action.
        native.sim.forward()
        held = render()
        try:
            native.sim.data.set_joint_qpos(joint, pose)
            native.sim.forward()
            left_behind = render()
        finally:
            native.sim.data.set_joint_qpos(joint, live)
            native.sim.forward()
        sham = render()
        return dict(held=held, left_behind=left_behind, sham=sham, name=name, rise=float(rise))
    return None


if __name__ == "__main__":
    import inspect
    source, dest = map(Path, sys.argv[1:])
    body = source.read_text()
    init = "bench = benchmark.get_benchmark_dict()"
    marker = '    elif m["cmd"] == "fingerprint":'
    assert body.count(marker) == body.count(init) == 1
    body = body.replace(init, inspect.getsource(paired_views) + "\n" + init)
    branch = '    elif m["cmd"] == "object_evidence":\n        send(conn, paired_views(env.env, initial, m.get("contains", "")))\n'
    dest.write_text(body.replace(marker, branch + marker))
