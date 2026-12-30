"""Publish a current, reproducible local study snapshot until the reserved window ends."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time

from overview import build as render
from paired import build as pair
from report import markdown
from first_change import write as compare_first_change
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"fair_motion_flow"))
from boundary_motion import main as revisions

ROOT=Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion")
STOP=datetime.fromisoformat("2026-12-30T17:58:00+00:00")


def count(path,pattern):
    return sum(1 for _ in path.glob(pattern))


def tick(root):
    report=root/"overview";report.mkdir(exist_ok=True)
    def read(path):
        return json.loads(path.read_text()) if path.is_file() else {}
    state=dict(utc=datetime.now(timezone.utc).isoformat(),stages={})
    live=state["stages"]
    for name in ("flow","anticipation"):
        path=root/name
        live[name]=dict(weights=count(path/"runs","*/step*.pt"),rollouts=count(path/"native","*/*.npz"),
                        trained=(path/"fit.complete").exists(),native_complete=(path/"native.complete").exists(),
                        delivered=(path/"delivery.json").exists(),latency=(path/"latency.json").is_file())
    live["upstream_mini"]=dict(weights=count(root/"pi_mini/runs","*/step*.msgpack"),native=count(root/"pi_mini/native","*/*.npz"),
                               parity=(root/"pi_mini/parity.json").exists(),delivered=(root/"pi_mini/delivery.json").exists())
    live["binary_credit"]=dict(fits=(root/"binary/fits.json").is_file(),native=count(root/"binary","*/target/*.npz"))
    live["grasp_disturbance"]=dict(verified_source=(root/"slip/smoke.json").is_file(),
                                   trajectories=count(root/"slip/target","*.npz"),audited=(root/"slip/verified.json").is_file())
    live["calendar_transfer"]=dict(sealed=(root/"calendar/registration.json").is_file(),trajectories=count(root/"calendar/target","*.npz"))
    live["anticipation_controls"]=dict(weights=count(root/"anticipation_controls","*/runs/*/step9600.pt"),
                                       trajectories=count(root/"anticipation_controls","*/native/*/*.npz"))
    live["released"]=read(root/"reference/verified.json")
    for study in ("disturbance_tapes", "tape_replication", "feedback_repair"):
        live[study] = dict(trajectories=count(root/study/"native","*/*.npz"), audited=(root/study/"verified.json").is_file())
    live["teacher"]=dict(source_branches=count(root/"teacher/source","*_wait.npz")+count(root/"teacher/source","*_now.npz"),
                         learned_weights=count(root/"teacher","*.pt"),target=count(root/"teacher/target","*.npz"),
                         delivered=(root/"teacher/delivery.json").exists())
    correction=root/"correction"
    live["consistent_noise"]=dict(flow=count(root/"overlap/native","*/*.npz"),released=count(root/"overlap_reference/trials","*.npz"))
    live["motor_handoff"]=dict(source_futures=count(correction/"source","*.npz"),learned_weights=count(correction,"*/runs/*/*.pt"),
                               target=count(correction,"*/native/*/*.npz"),delivered=(correction/"delivery.json").exists())
    live["compact_native"]=read(root/"native/progress.json")
    live["intact_weights"]=count(root/"intact/models","*.pt")
    live["credit_source"]=count(root/"credit/source/branches","*.npz")
    tmp=report/"status.part";tmp.write_text(json.dumps(state,indent=2)+"\n");tmp.replace(report/"status.json")
    return state


def main():
    last=None
    while True:
        try:
            state=tick(ROOT)
            key=json.dumps(state["stages"],sort_keys=True)
            if key!=last:
                pair(ROOT);render(ROOT);revisions(ROOT);compare_first_change(ROOT);markdown(ROOT);last=key
        except Exception as error:
            print(type(error).__name__,str(error),flush=True)
        if datetime.now(timezone.utc)>=STOP:break
        time.sleep(300)


if __name__=="__main__":main()

