"""Frozen zero-energy timing, for identical uniforms and the same learned motor."""
from pathlib import Path
import os,time
from native import Sim,episode,CASES
from data import sha
from network import NativePolicy
import torch
r=Path('/workspace/stock_act_pair')
os.environ.update(LIBERO_CONFIG_PATH=str(r/'cfg'),PYTHONPATH='/opt/aktok_recovery_sim/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
while not (r/'extra_0.ready').exists():
    if (r/'stop_new_work').exists():raise SystemExit
    time.sleep(10)
torch.set_num_threads(1)
sim=Sim(32767,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(r/'code/native_server.py'),log=str(r/'logs/neutral_sim.log'))
try:
    model=r/'models/turn_11_24000.pt';ck=sha(model);policy=NativePolicy(model,schedule='neutral')
    for case in CASES:
        if (r/'stop_new_work').exists():raise SystemExit
        episode(sim,policy,case,r,ck,'turn',11,24000,'neutral')
finally:sim.close()
