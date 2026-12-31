"""Confirm both five-control-density heads on independently registered native starts."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from common import Motor
from allocation import PROTOCOL, ROOT, OUT, trace, run, totals
from observer import Observer
from sim_client import Sim


def main():
    while not (OUT/"confirmation_lock.json").exists():
        time.sleep(10)
    lock=json.loads((OUT/"confirmation_lock.json").read_text())
    for name,sha in lock.items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==sha
    plans=json.loads((ROOT/"confirmation.json").read_text())
    layouts=plans["layouts"]
    PROTOCOL["splits"]["confirmation"]=layouts
    selection=json.loads((OUT/"selection.json").read_text())
    torch.set_num_threads(1)
    ck=torch.load(ROOT/"turn.pt",map_location="cpu",weights_only=False)
    net=Observer(ck["vision_dim"],ck["text_dim"],"turn");net.load_state_dict(ck["state"]);net.eval()
    motor=Motor()
    env=Sim(28731,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"allocation_env.log"))
    try:
        for suite in PROTOCOL["suites"]:
            trace(env,motor,net,"confirmation","fixed5",layouts[0],suite,0)
            name=f"{suite}_t0_i{layouts[0]}.npz"
            with np.load(OUT/"confirmation"/"fixed5"/name) as replay, np.load(ROOT/"outputs"/"confirmation"/"fixed5"/name) as native:
                for field in ("initial","success","steps","calls","actions"):
                    assert np.array_equal(replay[field],native[field]),(name,field)
        for mode in ("turn","state"):
            with np.load(OUT/(mode+".npz")) as packet:
                run(env,motor,net,"confirmation",mode,dict(packet),selection[mode])
        (OUT/"confirmation_complete.json").write_text(json.dumps({a:totals("confirmation",a) for a in ("turn","state")},indent=2))
    finally:
        env.close()


if __name__=="__main__":
    main()
