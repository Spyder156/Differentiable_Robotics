"""Client side (main Python with torch): launches the simulator server in the py3.8 venv and talks to it."""
import socket, pickle, struct, subprocess, time, os, numpy as np
class Sim:
    def __init__(self, port=5555, venv="/workspace/sim/venv/bin/python", server=None, log="/workspace/sim/server.log"):
        self.proc = subprocess.Popen([venv, server or os.environ.get("SIM_SERVER", "/workspace/sim/sim_server.py")], env=dict(os.environ, SIM_PORT=str(port)), stdout=open(log, "a"), stderr=subprocess.STDOUT)
        for _ in range(600):
            try: self.s = socket.create_connection(("127.0.0.1", port)); break
            except OSError: time.sleep(0.5)
        else: raise RuntimeError("sim server did not start; see " + log)
    def _send(self, obj): b = pickle.dumps(obj, protocol=4); self.s.sendall(struct.pack("!I", len(b)) + b)
    def _read_exact(self, size):
        buf = bytearray()
        while len(buf) < size:
            part = self.s.recv(min(1 << 20, size - len(buf)))
            if not part:
                raise ConnectionError(f"Simulator closed its connection after {len(buf)} of {size} bytes")
            buf.extend(part)
        return buf
    def _recv(self):
        header = self._read_exact(4)
        size = struct.unpack("!I", header)[0]
        return pickle.loads(self._read_exact(size))
    def reset(self, suite, task_id, init_id): self._send(dict(cmd="reset", suite=suite, task_id=task_id, init_id=init_id)); return self._recv()
    def fresh_reset(self, suite, task_id, init_id):
        self._send(dict(cmd="reset", fresh=True, suite=suite, task_id=task_id, init_id=init_id)); return self._recv()
    def step(self, action): self._send(dict(cmd="step", action=np.asarray(action, np.float64).tolist())); return self._recv()   # plain list: the server runs numpy 1.22 and cannot unpickle numpy-2 arrays
    def replay_goals(self, actions):
        self._send(dict(cmd="replay_goals", actions=np.asarray(actions,np.float64).tolist())); return self._recv()
    def fingerprint(self):
        self._send(dict(cmd="fingerprint")); return self._recv()
    def grip_pair(self):
        self._send(dict(cmd="grip_pair")); return self._recv()
    def project(self, points): self._send(dict(cmd="project", points=np.asarray(points, np.float64).tolist())); return self._recv()
    def close(self):
        try: self._send(dict(cmd="close"))
        except Exception: pass
        self.proc.wait(timeout=30)
