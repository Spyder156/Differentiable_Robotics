"""Deploy both learned handoff decisions directly from arriving frames and robot feedback."""
import json
import os
from pathlib import Path
from driver import ROOT, Camera, read_actor
from intention import load
from live import exact_clock_call, model_sha, vector
from option_rollout import run_one
from stream_clock import LiveClock
from stream import finish

def main():
    spec=json.loads((ROOT/"handoff_protocol.json").read_text())
    rows=[r for r in spec["rows"] if r["split"]=="test" and r["mode"] in ("nominal","offset_far")]
    assert len(rows)==18
    camera=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]));vector.camera=camera
    actor=read_actor(ROOT/"bidi_11.pt");motor=ROOT/"option/option11.pt";adapter=load(motor);weight=model_sha(motor)
    assert weight==spec["actor"]
    path=Path("/tmp/aktok_recovery_handoff/gates.pt");clock_sha=model_sha(path)
    clocks={k:exact_clock_call(lambda:LiveClock.from_file(path,actor,camera.language[0],family="handoff",name=k)) for k in ("signed","direct")}
    def case(row):
        for kind,clock in clocks.items():
            yield from run_one(row,"late_"+kind,actor,adapter,camera,None,weight,gate_sha=clock_sha,
                         prefix_root="handoff/live",release_offsets=tuple(spec["exit_delays"]),exit_gate=clock)
    vector(rows,2,case)
if __name__=="__main__":
    try:main()
    finally:finish()
