"""Register and check a direct live replication of the two option exit rules."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from workflow import BASE,HERE,SSH,read,sha,send,wait
from workflow import CAM

def main(root):
    folder=root/"handoff";spec=read(folder/"protocol.json")
    ids=[r["id"] for r in spec["rows"] if r["split"]=="test" and r["mode"] in ("nominal","offset_far")]
    assert len(ids)==18
    registration=dict(parent=sha(folder/"protocol.json"),cases=ids,method="Run both learned exits from live observations on the ordinary and large-displacement starts from all nine instructions. No archived action override. Verify switch, terminal outcome and applied command equivalence to the frozen selection on each start.")
    registry=folder/"live_protocol.json"
    if registry.exists():assert read(registry)==registration
    else:registry.write_text(json.dumps(registration,indent=2)+"\n")
    send(HERE/"live.py",BASE+"/study/handoff_live.py")
    wait(root/"coverage/native.complete");wait(folder/"decision_lock.json")
    command=f"cd {BASE} && env RECOVERY_INTEGRATION={BASE} INERTIA_V1C={CAM} PYTHONPATH={BASE}/gates OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u study/handoff_live.py"
    subprocess.run([sys.executable,str(HERE.parent/"recovery_integration_native/relay.py"),str(root),*SSH,command],check=True)
    choices=read(folder/"decisions.json")["rows"];results={}
    for kind in ("signed","direct"):
        rows=[]
        for rid in ids:
            selected=choices[rid][kind]["choice"]
            path=root/"native/intent/test/late_active"/(rid+".npz") if selected=="carry" else folder/"test"/selected/(rid+".npz")
            with np.load(path) as paired,np.load(folder/"live/test"/("late_"+kind)/(rid+".npz")) as actual:
                expected=-1 if selected=="carry" else int(paired["release"])
                a=actual["a"];b=paired["a"];n=min(len(a),len(b))
                rows.append(dict(id=rid,choice=selected,expected_tick=expected,observed_tick=int(actual["release_tick"]),
                     expected_goal=int(paired["success"]),observed_goal=int(actual["success"]),
                     initial_match=str(actual["initial"])==str(paired["initial"]),action_max=float(np.max(np.abs(a[:n]-b[:n]))),
                     equal_controls=np.array_equal(a,b)))
        results[kind]=dict(n=len(rows),correct_switch=sum(r["expected_tick"]==r["observed_tick"] for r in rows),
                  identical_goal=sum(r["expected_goal"]==r["observed_goal"] for r in rows),fully_equal_controls=sum(r["equal_controls"] for r in rows),
                  successes=sum(r["observed_goal"] for r in rows),rows=rows)
    (folder/"live_summary.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":main(Path(sys.argv[1]))
