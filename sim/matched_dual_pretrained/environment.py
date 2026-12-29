"""Small native LIBERO observation server for the public OpenPI checkpoint study."""
import hashlib
import os
from multiprocessing.connection import Listener
from pathlib import Path
import sys

import numpy as np
PUBLIC=Path("/opt/aktok_recovery_sim/LIBERO")
sys.path.insert(0,str(PUBLIC))
cfg=Path("/workspace/matched_flow/libero_config")
cfg.mkdir(exist_ok=True)
lib=PUBLIC/"libero/libero"
config=cfg/"config.yaml"
if not config.exists():
    body={"benchmark_root":lib,"bddl_files":lib/"bddl_files","init_states":lib/"init_files",
          "assets":lib/"assets","datasets":PUBLIC}
    config.write_text("".join(k+": "+str(v)+"\n" for k,v in body.items()))
os.environ["LIBERO_CONFIG_PATH"]=str(cfg)
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv


def emit(obs,env,done,name):
    quat=obs["robot0_eef_quat"].copy()
    w=np.clip(quat[-1],-1,1)
    denom=np.sqrt(1-w*w)
    axis=quat[:3]*2*np.arccos(w)/denom if denom>1e-8 else np.zeros(3)
    q=np.concatenate([obs["robot0_eef_pos"],axis,obs["robot0_gripper_qpos"]]).astype("f")
    return dict(front=np.ascontiguousarray(obs["agentview_image"][::-1,::-1]),
                wrist=np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1,::-1]),q=q,
                physics=hashlib.sha256(np.asarray(env.get_sim_state()).tobytes()).hexdigest(),
                done=bool(done),task=name)


def serve(socket):
    env=None
    with Listener(socket,family="AF_UNIX") as server,server.accept() as client:
        while True:
            msg=client.recv()
            if msg is None:break
            if "suite" in msg:
                if env is not None:env.close()
                np.random.seed(7)
                suite=benchmark.get_benchmark_dict()["libero_"+msg["suite"]]()
                task=suite.get_task(msg["index"]);name=task.language
                env=OffScreenRenderEnv(bddl_file_name=str(lib/"bddl_files"/task.problem_folder/task.bddl_file),
                                       camera_heights=256,camera_widths=256)
                env.seed(7);env.reset();obs=env.set_init_state(suite.get_task_init_states(msg["index"])[msg["layout"]])
                for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                factor=float(msg.get("friction",1))
                model=env.env.sim.model
                collision=(model.geom_contype!=0)|(model.geom_conaffinity!=0)
                count=int(collision.sum())
                if factor!=1:
                    initial=model.geom_friction[collision,0].copy()
                    model.geom_friction[collision,0]=initial*factor
                    assert count and (initial>0).any() and np.allclose(model.geom_friction[collision,0],initial*factor)
                done=False
            else:
                obs,_,done,_=env.step(msg["action"])
            rec=emit(obs,env,done,name);rec.update(friction=factor,modified_geoms=count if factor!=1 else 0)
            client.send(rec)
        if env is not None:env.close()


if __name__=="__main__":serve(sys.argv[1])
