"""Check producer hashes, blind choices, and seed-by-seed returns in the corrected ACT study."""
import json

from actuator_study import HERE
from drive import json_file
from prepare import digest


def verify():
    spec=json.loads((HERE/"protocol.json").read_text());files={}
    for part in ("calibration","test"):
        for row in (r for r in spec["rows"]if r["split"]==part):
            uid=row["id"];files[f"{part}/sensor/{uid}.npz"]=None
            for arm in ("fixed","always_early","always_late"):files[f"{part}/sealed/{uid}_{arm}.npz"]=None
    assert len(files)==420
    for line in (HERE/"transfer.jsonl").read_text().splitlines():
        proof=json.loads(line);rel=proof["name"]
        if rel in files:
            if files[rel] is not None:assert files[rel]==proof["sha"]
            files[rel]=proof["sha"]
    for name,expected in files.items():assert expected and expected==digest(HERE/name),name
    early=json.loads((HERE/"preterminal_decisions.json").read_text());final=json.loads((HERE/"decisions.json").read_text())
    assert early["rows"]==final["rows"] and early["weights_sha256"]==final["weights_sha256"]
    result=json.loads((HERE/"results.json").read_text());measured={r["id"]:r for r in result["cases"]}
    scores={}
    for name in ("signed","direct","age","blind_signed","transfer_signed","transfer_direct"):
        per=[]
        for ix,seed in enumerate((11,22,33)):
            counts={k:{"goals":0,"calls":0,"cases":0}for k in ("all","enrolled","excluded")}
            for r in final["rows"]:
                pair=r["methods"][name];av=r["available"]
                action="always_early"if av[0]and pair["early"][ix]>0 else "always_late"if av[1]and pair["late"][ix]>0 else "fixed"
                actual=measured[r["id"]];cell=actual["per"][action]
                for k in ("all","excluded"if actual["unseen"]else "enrolled"):
                    q=counts[k];q["goals"]+=cell["success"];q["calls"]+=cell["extra"];q["cases"]+=1
            per.append(dict(seed=seed,**counts))
        scores[name]=per
    json_file(HERE/"seed_stability.json",scores)
    json_file(HERE/"verified.json",dict(native_futures=315,sensor_files=105,verified_producer_file_count=len(files),
       recording_transfer_sha256=digest(HERE/"transfer.jsonl"),independent_input_only_choices_identical=True,
       preterminal_seal=digest(HERE/"preterminal_decision_lock.json"),official_decision_seal=digest(HERE/"decision_lock.json"),
       results=digest(HERE/"results.json"),individual_heads=digest(HERE/"seed_stability.json"),
       gate_weights_sha256=early["weights_sha256"],observer=digest(HERE/"observer_diagnostic.json"),
       browser=digest(HERE/"browser_verified.json")))


if __name__=="__main__":verify()
