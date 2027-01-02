"""Build the dedicated paired variant without changing the original simulator server."""
from pathlib import Path


root=Path("/workspace/libero_backend_v1/code")
source=(root/"sim_server.py").read_text()
old='env.seed(0); env.reset(); init = ts.get_task_init_states(m["task_id"]); obs = env.set_init_state(init[m["init_id"] % len(init)])'
new='init = ts.get_task_init_states(m["task_id"]); obs, scene_record = reset_scene(env, m["suite"], m["task_id"], m["init_id"], init[m["init_id"] % len(init)])'
assert source.count(old)==1
source=source.replace(old,new)
old='img, state, wrist = obs_pack(obs); send(conn, dict(img=img, wrist=wrist, state=state, task=task.language, max_steps=MAX_STEPS[name], n_init=len(init)))'
assert source.count(old)==1
source=source.replace(old,'img, state, wrist = obs_pack(obs); front0, wrist0, scene = first_observation(env,scene_record,img,wrist,state); send(conn, dict(img=front0, wrist=wrist0, state=state, task=task.language, max_steps=MAX_STEPS[name], n_init=len(init), scene=scene))')
source=source.replace('import os, sys, socket','from paired_scene import reset_scene, first_observation\nimport os, sys, socket',1)
(root/"paired_server.py").write_text(source)
legacy=(root/"native_env.py").read_text()
if '"code/sim_server.py"' in legacy:
    (root/"native_env_legacy.py").write_text(legacy)
legacy=(root/"native_env_legacy.py").read_text()
assert legacy.count('"code/sim_server.py"')==1
paired=legacy.replace('"code/sim_server.py"','"code/paired_server.py"').replace(
        '    rt=Path("/opt/aktok_recovery_sim")', '    os.environ["PYTHONHASHSEED"]="0"\n    rt=Path("/opt/aktok_recovery_sim")')
line='return [env.fingerprint()]+[digest(obs[k]) for k in ("img","wrist","state")]'
assert paired.count(line)==1
paired=paired.replace(line,'return [obs["scene"]["matched_initial_sha256"] if "scene" in obs else env.fingerprint()]+[digest(obs[k]) for k in ("img","wrist","state")]')
(root/"paired_env.py").write_text(paired)
