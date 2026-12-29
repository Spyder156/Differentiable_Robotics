"""Compare recovery policies on new native scenes with an identical opportunity and base actor."""
import json
import os
from pathlib import Path
from driver import ROOT,Camera,read_actor
from intention import load
from live import model_sha,vector
from option_rollout import run_one
from stream import finish

def main():
    spec=json.loads((ROOT/"coverage_protocol.json").read_text())
    paths={"late_original":ROOT/"option/option11.pt","late_supported":ROOT/"coverage_supported/option11.pt",
           "late_expanded":ROOT/"coverage_expanded/option11.pt"}
    locks=json.loads((ROOT/"coverage_weights_lock.json").read_text())
    for name,p in paths.items():assert model_sha(p)==locks[name]
    adapters={name:load(p) for name,p in paths.items()};actor=read_actor(ROOT/"bidi_11.pt")
    cam=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]));vector.camera=cam
    def case(row):
        common=yield from run_one(row,"carry",actor,adapters["late_original"],cam,None,locks["late_original"],prefix_root="coverage")
        for name,adapter in adapters.items():
            yield from run_one(row,name,actor,adapter,cam,common,locks[name],prefix_root="coverage")
    resume=ROOT/"coverage_testing_done.txt"
    done=set(resume.read_text().splitlines()) if resume.exists() else set()
    pending=[r for r in spec["target"] if r["id"] not in done]
    if pending:vector(pending,2,case)
if __name__=="__main__":
    try:main()
    finally:finish()
