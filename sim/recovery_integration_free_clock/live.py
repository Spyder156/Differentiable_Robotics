"""Deploy both clocks from live camera and robot state with no recorded action prefix."""
import json
import os
from pathlib import Path
from driver import ROOT, Camera, read_actor
from intention import load
from live import exact_clock_call, model_sha, vector
from option_rollout import run_one
from stream import finish
from stream_clock import LiveClock

def run():
    spec=json.loads((ROOT/"phase_grid.json").read_text())
    camera=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]));vector.camera=camera
    actor=read_actor(ROOT/"bidi_11.pt")
    path=ROOT/"option/option11.pt";adapter=load(path);assert model_sha(path)==spec["actor"]
    gate_file=ROOT/"phase_grid_gates.pt";gate_sha=model_sha(gate_file)
    heads={name:exact_clock_call(lambda:LiveClock.from_file(gate_file,actor,camera.language[0],family="phase_grid",name=name))
           for name in ("signed","direct")}
    def case(row):
        for name,head in heads.items():
            yield from run_one(row,name,actor,adapter,camera,None,spec["actor"],gate=head,gate_sha=gate_sha,
                               prefix_root="phase_grid/live",grid=spec["grid"])
    vector([r for r in spec["rows"] if r["split"]=="test"],2,case)
if __name__=="__main__":
    try:run()
    finally:finish()
