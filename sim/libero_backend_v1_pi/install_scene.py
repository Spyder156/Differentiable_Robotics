"""Build the dedicated paired variant without changing the original simulator server."""
from pathlib import Path


root=Path("/workspace/libero_backend_v1/code")
source=(root/"sim_server.py").read_text()
old='env.seed(0); env.reset(); init = ts.get_task_init_states(m["task_id"]); obs = env.set_init_state(init[m["init_id"] % len(init)])'
new='init = ts.get_task_init_states(m["task_id"]); obs, scene_record = reset_scene(env, m["suite"], m["task_id"], m["init_id"], init[m["init_id"] % len(init)])'
assert source.count(old)==1
source=source.replace(old,new)
# Preserve the upstream constructor, exact settling controllers, and camera sampling.
start=source.index('        if m.get("fresh", False):')
end=source.index('    elif m["cmd"] == "replay_goals":',start)
case=source[start:end]
cut=case.index('        img, state, wrist = obs_pack(obs); send(conn')
case=case[:cut]
normal='        for _ in range(10): obs, _, _, _ = env.step([0.0] * 6 + [-1.0])'
assert case.count(normal)==1
case=case.replace(normal,'        stages = [diagnostics(env,scene_record)["physics"]]\n'
                         '        for _ in range(10):\n'
                         '            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])\n'
                         '            stages.append(diagnostics(env,scene_record)["physics"])')
case+='        return (env, scene_record, *obs_pack(obs), stages)\n'
case='        def candidate():\n            global cur, env, init, initial\n'+''.join('    '+l for l in case.splitlines(True))
case+=('        current, scene_record, img, state, wrist, stages = candidate()\n'
       '        try:\n'
       '            front0, wrist0, scene = first_observation(current,scene_record,img,wrist,state,stages,candidate)\n'
       '        except RasterExhausted as exc:\n'
       '            send(conn, dict(reset_withheld=True, raster_report=str(exc)))\n'
       '            continue\n'
       '        send(conn, dict(img=front0, wrist=wrist0, state=state, task=task.language, max_steps=MAX_STEPS[name], n_init=len(init), scene=scene))\n')
source=source[:start]+case+source[end:]
source=source.replace('import os, sys, socket','from paired_scene import reset_scene, first_observation, diagnostics, RasterExhausted\nimport os, sys, socket',1)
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
start_line='    return Sim(port,str(rt/"venv/bin/python"),str(ROOT/"code/paired_server.py"),str(ROOT/f"logs/env_{port}.log"))'
assert paired.count(start_line)==1
paired=paired.replace(start_line,start_line.replace("return Sim(", "return CheckedSim("))
line='def start(port):'
assert paired.count(line)==1
paired=paired.replace(line,'''class WithheldReset(RuntimeError):
    pass


class CheckedSim(Sim):
    def fresh_reset(self, suite, task_id, init_id):
        observation = super().fresh_reset(suite, task_id, init_id)
        if observation.get("reset_withheld"):
            raise WithheldReset(observation["raster_report"])
        return observation


'''+line)
(root/"paired_env.py").write_text(paired)
