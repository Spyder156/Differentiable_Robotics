"""Exact language-conditioned fixed-ten anchor used by the native LIBERO runner."""
import os
from pathlib import Path
import torch
os.environ.setdefault('RUN','tok7_lang_fixed10')
os.environ['TASK_EMB']='0'
import tokenizer_train5 as original
original.TASK_EMB=0
D=original.D
BASE=Path(os.environ.get('AKTOK_ROOT','/workspace/aktok'))/'tokenizer5/tok7_lang_fixed10'


def components(device,include_surface=False):
    ck=torch.load(BASE/'policy.pt',map_location=device,weights_only=True)
    dec=original.DestDecoder().to(device).eval();dec.load_state_dict(ck['dec'])
    planner=original.Policy(D).to(device).eval();planner.load_state_dict(ck['pol'],strict=False)
    for m in (dec,planner):m.requires_grad_(False)
    if not include_surface:return planner,dec
    surf=original.Surface().to(device).eval();surf.load_state_dict(torch.load(BASE/'model.pt',map_location=device,weights_only=True)['surf'])
    return surf.eval(),planner,dec


def next_move(planner,scene,memory):
    memory=memory[-126:]
    U=scene.new_zeros(1,len(memory)+1,2*D)
    if memory:U[0,:-1]=torch.stack(memory)
    return planner(torch.zeros(1,device=scene.device,dtype=torch.long),scene[None],U)[0,-1]
