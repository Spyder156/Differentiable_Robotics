"""Grade sealed within- and cross-motor decisions on paired terminal futures."""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"recovery_integration_eval"))
from common import paired

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(root):
    folder=root/"transfer";lock=read(folder/"decision_lock.json")
    main=read(root/"foundation/summary.json");cal=read(root/"foundation_source/summary.json")
    cases={r["id"]:r for r in main["rows"]}
    assisted={r["id"]:r for r in cal["rows"]}
    native={r["id"]:r for r in read(root/"native/protocol.json")["rows"] if r["split"]=="test"}
    all_results={}
    for target in ("act","pi"):
        records={rid:dict(id=rid,task=r["task"],mode=r["mode"],heldout=native[rid]["meta"]["heldout"],goals={},choices={}) for rid,r in cases.items()}
        for src in ("act","pi"):
            name=src+"_to_"+target;path=folder/src/f"decisions_for_{target}.json"
            assert sha(path)==lock[name]["decisions"]
            rows=read(path)["rows"];assert len(rows)==90
            for row in rows:
                rid=row["id"];r=records[rid];labels=assisted[rid]["goals"]
                for kind in ("signed","direct"):
                    action=row["reference_retry"][kind]["choice"]
                    key=src+"_"+kind
                    if target=="act":act="act_"+action
                    else:act={"carry":"carry10","early_retry":"early_retry10","late_retry":"late_retry10"}[action]
                    r["choices"][key]=action;r["goals"][key]=labels[act]
                r["goals"]["ordinary"]=labels["act_carry" if target=="act" else "carry10"]
                r["goals"]["own_proprio"]=labels["act_calibrated" if target=="act" else "pi_calibrated"]
        panels={}
        for group,subset in (("all",list(records.values())),("enrolled",[r for r in records.values() if not r["heldout"]]),
                             ("withheld",[r for r in records.values() if r["heldout"]])):
            goals={k:sum(r["goals"][k] for r in subset) for k in subset[0]["goals"]}
            choices={k:sum(r["choices"][k]!="carry" for r in subset) for k in subset[0]["choices"]}
            comps={}
            for src in ("act","pi"):
                a=src+"_signed"
                for b in (src+"_direct","ordinary","own_proprio"):
                    comps[a+"_vs_"+b]=paired([r["goals"][a] for r in subset],[r["goals"][b] for r in subset],[r["task"] for r in subset])
            panels[group]=dict(n=len(subset),goals=goals,requests=choices,comparisons=comps)
        all_results[target]=dict(panels=panels,rows=list(records.values()))
    (folder/"summary.json").write_text(json.dumps(dict(results=all_results,lock=sha(folder/"decision_lock.json")),indent=2)+"\n")
    for target,results in all_results.items():print(target,results["panels"]["all"]["goals"])

if __name__=="__main__":main(Path(sys.argv[1]))
