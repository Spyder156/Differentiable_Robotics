"""Add a batched step transport, leaving the four native control ticks and rendering unchanged."""
from pathlib import Path
import sys
source=Path(sys.argv[1]).read_text();needle='    elif m["cmd"] == "step":'
assert source.count(needle)==1
code='''    elif m["cmd"] == "servo_batch":
        states=[];dones=[]
        for command in m['actions']:
            obs, rew, done, info = env.step(np.asarray(command, dtype=np.float64).tolist())
            img, state, wrist = obs_pack(obs)
            states.append(state.copy());dones.append(bool(done))
        send(conn, dict(img=img, state=state, wrist=wrist, states=np.asarray(states), dones=dones))
'''
Path(sys.argv[2]).write_text(source.replace(needle,code+needle))
