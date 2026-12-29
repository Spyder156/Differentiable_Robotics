"""Replay continued and terminated recovery from the exact same physical prefix."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from workflow import original,read
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("grid_atlas",HERE.parent/"recovery_integration_free_clock/view.py")
atlas=importlib.util.module_from_spec(spec);spec.loader.exec_module(atlas)

def main(root):
    result=read(root/"handoff/summary.json");dest=root/"reader/handoff";(dest/"frames").mkdir(parents=True,exist_ok=True)
    participants={r["id"]:r for r in read(root/"handoff/protocol.json")["rows"] if r["split"]=="test"}
    names=dict(ordinary="Ordinary ACT",carry="Recovery stays active",exit_15="Hand off after 15 ticks",
               exit_55="Hand off after 55 ticks",signed="Learned geometric handoff",direct="Learned direct handoff")
    cases=[]
    for row in result["rows"]:
        rid=row["id"];case=participants[rid];films={}
        for arm in ("ordinary","carry","exit_15","exit_55"):
            if arm=="ordinary":p=root/"native/test/sealed"/(rid+"_carry.npz")
            elif arm=="carry":p=original(root,"test",rid)
            else:p=root/"handoff/test"/arm/(rid+".npz")
            f=atlas.save_film(p,dest,"release" if arm.startswith("exit_") else "fork")
            with np.load(p) as recording:
                entry=int(recording["entry"]) if arm.startswith("exit_") else int(recording["fork"])
            films[arm]=dict(frames=f["times"],success=f["goal"],image=f["src"],decision=-1,entry=entry,
                            release=f["switch"] if arm.startswith("exit_") else -1,terminal=f["steps"])
            if arm=="carry":instruction=f["instruction"]
        for kind in ("signed","direct"):films[kind]=films[row["choices"][kind]]
        cases.append(dict(id=rid,task=case["task_name"],layout=case["init"],mode=case["mode"],instruction=instruction,arms=films))
    data=dict(title="When should recovery give control back?",intro="Every recovery branch starts from the learned late-entry intention and the same native state. A handoff lets unmodified ACT choose its next action chunk using the actual robot state and camera history. The two candidate handoffs occur on ordinary plan launches. Scrub both camera views to see whether the handoff preserves a recovered grasp through task completion.",names=names,cases=cases,
              panels={k:dict(n=v["n"],goals=v["goal"]) for k,v in result["groups"].items()})
    (dest/"data.js").write_text("window.STUDY="+json.dumps(data,separators=(",",":"))+";\n")
    shutil.copyfile(HERE.parent/"recovery_integration_mechanism/replays.html",dest/"index.html")

if __name__=="__main__":main(Path(sys.argv[1]))
