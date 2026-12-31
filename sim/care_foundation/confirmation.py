"""A prospective confirmation of the primary, calibration-selected actuator policy."""
import hashlib
import json
import time

import torch
from common import Motor
from observer import Observer
from sim_client import Sim
from study import PROTOCOL, ROOT, deploy, totals


def main():
    plan=json.loads((ROOT/"confirmation.json").read_text())
    PROTOCOL["splits"]["confirmation"]=plan["layouts"]
    torch.set_num_threads(1)
    ck=torch.load(ROOT/"turn.pt",map_location="cpu",weights_only=False)
    observer=Observer(ck["vision_dim"],ck["text_dim"],"turn")
    observer.load_state_dict(ck["state"])
    observer.eval()
    motor=Motor()
    env=Sim(28721,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"env.log"))
    try:
        deploy(env,motor,observer,"confirmation","fixed")
        while not (ROOT/"confirmation_lock.json").exists():
            time.sleep(10)
        lock=json.loads((ROOT/"confirmation_lock.json").read_text())
        for filename, digest in lock["files"].items():
            assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==digest
        selected=json.loads((ROOT/"selection.json").read_text())["selected"]
        deploy(env,motor,observer,"confirmation","learned",selected)
        (ROOT/"confirmation_complete.json").write_text(json.dumps({a:totals("confirmation",a) for a in plan["arms"]},indent=2))
    finally:
        env.close()


if __name__=="__main__":
    main()
