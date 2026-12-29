"""Show the additional teaching examples' effect on native policy rollouts."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from source import HERE,read
s=importlib.util.spec_from_file_location("grid_atlas",HERE.parent/"recovery_integration_free_clock/view.py")
atlas=importlib.util.module_from_spec(s);s.loader.exec_module(atlas)

def main(root, replicate=False):
    name="coverage_seed22" if replicate else "coverage"
    folder=root/name;result=read(folder/"summary.json")
    dest=root/"reader"/name;(dest/"frames").mkdir(parents=True,exist_ok=True)
    names={"carry":"Ordinary ACT","late_original":"55 original successes","late_supported":"55 + 36 on the original four instructions",
           "late_expanded":"55 + 36 spread across six instructions"}
    cases=[]
    for row in result["rows"]:
        rid=row["id"];films={}
        for method in names:
            f=atlas.save_film(folder/"test"/method/(rid+".npz"),dest)
            films[method]=dict(frames=f["times"],image=f["src"],success=f["goal"],decision=f["switch"],terminal=f["steps"])
        cases.append(dict(id=rid,task=row["task"],mode=row["mode"],layout=row["layout"],instruction=f["instruction"],arms=films))
    payload=dict(title=f"Does broader recovery teaching improve task completion? · Seed {22 if replicate else 11}",intro="Three learned recovery policies enter at the same late opportunity and then generate all actions from their own observations. The ordinary policy gives the no-entry comparison. In the two expanded training sets the number of additional trajectories and the optimization budget are identical. One teaches familiar instructions again. The other replaces fourteen of those examples with successful recovery for two instructions previously missing from the recovery dataset. Evaluation uses two further layouts, nine instructions and three conditions.",names=names,cases=cases,panels={k:dict(n=p["n"],goals=p["goal"]) for k,p in result["panels"].items()})
    (dest/"data.js").write_text("window.STUDY="+json.dumps(payload,separators=(",",":"))+";\n")
    shutil.copyfile(HERE.parent/"recovery_integration_mechanism/replays.html",dest/"index.html")
if __name__=="__main__":main(Path(sys.argv[1]), "--replicate" in sys.argv[2:])
