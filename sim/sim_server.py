"""LIBERO simulator server (runs in the Python 3.8 venv). One TCP connection, pickle messages.
requests: {"cmd": "reset", "suite": str, "task_id": int, "init_id": int}  -> {"img": (256,256,3) uint8 ROTATED 180 (matches the
          physical-intelligence/libero dataset orientation), "state": (8,), "task": str, "max_steps": int}
          {"cmd": "step", "action": (7,) float}  -> {"img", "state", "done": bool, "success": bool}
          {"cmd": "close"}
state = [eef xyz (3), eef axis-angle (3), gripper qpos (2)] as in the dataset.
env: OffScreenRenderEnv at 256x256, seeded 0 before every reset (openpi: the seed affects object positions)."""
import os, sys, socket, pickle, struct, math, numpy as np
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl"); os.environ.setdefault("LIBERO_CONFIG_PATH", "/workspace/sim/cfg")
sys.path.insert(0, "/workspace/sim/LIBERO")
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
PORT = int(os.environ.get("SIM_PORT", "5555")); RES = 256
SUITES = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "10": "libero_10", "90": "libero_90"}
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
def quat2axisangle(quat):
    quat = quat.copy(); quat[3] = max(-1.0, min(1.0, quat[3])); den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0): return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den
def obs_pack(obs):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])      # rotate 180: dataset orientation
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])   # wrist camera, same rotation (openpi does both)
    state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
    return img, state, wrist
def send(conn, obj): b = pickle.dumps(obj, protocol=4); conn.sendall(struct.pack("!I", len(b)) + b)
def recv(conn):
    hdr = b""
    while len(hdr) < 4:
        c = conn.recv(4 - len(hdr))
        if not c: return None
        hdr += c
    n = struct.unpack("!I", hdr)[0]; buf = b""
    while len(buf) < n: buf += conn.recv(min(1 << 20, n - len(buf)))
    return pickle.loads(buf)
bench = benchmark.get_benchmark_dict(); env = None; cur = None; suite_obj = {}
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", PORT)); srv.listen(1); print("sim server ready on", PORT, flush=True)
conn, _ = srv.accept()
while True:
    m = recv(conn)
    if m is None or m["cmd"] == "close": break
    if m["cmd"] == "reset":
        name = SUITES[m["suite"]]
        if name not in suite_obj: suite_obj[name] = bench[name]()
        ts = suite_obj[name]; task = ts.get_task(m["task_id"]); key = (name, m["task_id"])
        if cur != key:
            if env is not None: env.close()
            env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file), camera_heights=RES, camera_widths=RES); cur = key
        env.seed(0); env.reset(); init = ts.get_task_init_states(m["task_id"]); obs = env.set_init_state(init[m["init_id"] % len(init)])
        for _ in range(10): obs, _, _, _ = env.step([0.0] * 6 + [-1.0])      # settle, as in openpi's eval (10 no-op steps)
        img, state, wrist = obs_pack(obs); send(conn, dict(img=img, wrist=wrist, state=state, task=task.language, max_steps=MAX_STEPS[name], n_init=len(init)))
    elif m["cmd"] == "project":   # world points (N,3) -> pixel (row, col) in the ROTATED 256x256 agentview image
        M = get_camera_transform_matrix(env.env.sim, "agentview", RES, RES); px = project_points_from_world_to_camera(np.asarray(m["points"], dtype=np.float64), M, RES, RES)
        send(conn, dict(px=(RES - 1 - np.asarray(px)).tolist(), M=M.tolist()))
    elif m["cmd"] == "step":
        obs, rew, done, info = env.step(np.asarray(m["action"], dtype=np.float64).tolist()); img, state, wrist = obs_pack(obs)
        send(conn, dict(img=img, wrist=wrist, state=state, done=bool(done), success=bool(done)))
conn.close(); srv.close(); print("sim server closed", flush=True)
