"""Replicate the sealed timing rules with a new draw of the stochastic action motor."""
import json
import numpy as np
import torch
from allocation import ROOT,OUT,PROTOCOL,run,totals
from common import Motor
from observer import Observer
from sim_client import Sim


def main():
    PROTOCOL["draw"]=230
    PROTOCOL["splits"]["noise"]=PROTOCOL["reserve"]
    arms=json.loads((ROOT/"noise_protocol.json").read_text())["arms"]
    selection=json.loads((OUT/"selection.json").read_text())
    torch.set_num_threads(1);motor=Motor()
    ck=torch.load(ROOT/"turn.pt",map_location="cpu",weights_only=False)
    net=Observer(ck["vision_dim"],ck["text_dim"],"turn");net.load_state_dict(ck["state"]);net.eval()
    env=Sim(28737,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"noise_env.log"))
    try:
        for arm in arms:
            model=None;cut=0
            if arm in ("turn","state"):
                with np.load(OUT/(arm+".npz")) as f:model=dict(f)
                cut=selection[arm]
            run(env,motor,net,"noise",arm,model,cut)
        (OUT/"noise_complete.json").write_text(json.dumps({a:totals("noise",a) for a in arms},indent=2))
    finally:env.close()


if __name__=="__main__":main()
