"""Independent geometry controls, then two fresh layouts using the sealed full policy."""
import json

import torch
from common import Motor
from observer import Observer
from sim_client import Sim
from study import PROTOCOL, ROOT, deploy, fit, totals


def main():
    torch.set_num_threads(1)
    assert (ROOT/"complete.json").exists()
    selected = json.loads((ROOT/"selection.json").read_text())["selected"]
    ck = torch.load(ROOT/"turn.pt", map_location="cpu", weights_only=False)
    observer = Observer(ck["vision_dim"], ck["text_dim"], "turn")
    observer.load_state_dict(ck["state"])
    observer.eval()
    motor = Motor()
    env = Sim(28720, venv="/opt/aktok_recovery_sim/venv/bin/python", server=str(ROOT/"sim_server.py"), log=str(ROOT/"env.log"))
    try:
        PROTOCOL["splits"]["reserve"] = PROTOCOL["reserve"]
        for arm in ("learned","fixed"):
            deploy(env,motor,observer,"reserve",arm,selected if arm=="learned" else None)
        candidates=fit(motor_context=True)
        ranking=[]
        for candidate in candidates:
            deploy(env,motor,observer,"calibration",candidate["arm"],candidate)
            scores=totals("calibration",candidate["arm"])
            ranking.append(((-scores["wins"],scores["steps"],scores["changes"],candidate["arm"]),candidate,scores))
        ranking.sort(key=lambda r:r[0])
        context=ranking[0][1]
        (ROOT/"context_selection.json").write_text(json.dumps(ranking,indent=2))
        deploy(env,motor,observer,"test","motor_context",context)
        deploy(env,motor,observer,"test","task_schedule")
        (ROOT/"ablation_complete.json").write_text(json.dumps({a:totals("test",a) for a in ("motor_context","task_schedule")},indent=2))
    finally:
        env.close()


if __name__=="__main__":
    main()
