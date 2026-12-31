"""Test an instruction-matched calibration calendar against current-scene decisions."""
import argparse
import json
from pathlib import Path
import torch
from allocation import ROOT,OUT,PROTOCOL,run,totals
from common import Motor
from sim_client import Sim


def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("confirmation","test","reserve"))
    args=p.parse_args()
    if args.split=="confirmation":
        PROTOCOL["splits"]["confirmation"]=json.loads((ROOT/"confirmation.json").read_text())["layouts"]
    torch.set_num_threads(1)
    motor=Motor()
    env=Sim(28736,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"calendar_env.log"))
    try:
        run(env,motor,None,args.split,"task_schedule")
        (OUT/(args.split+"_calendar_complete.json")).write_text(json.dumps(totals(args.split,"task_schedule"),indent=2))
    finally:env.close()


if __name__=="__main__":main()
