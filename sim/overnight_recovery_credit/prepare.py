"""Build sensor-only prefix histories and separately seal the two physical futures."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,obj):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def prepare(root):
    source=root/"evidence/recovery"
    dest=root/"encoder_ablation/recovery_credit"
    dest.mkdir(exist_ok=True)
    manifest={};goals={};rows=[];sensors={k:[] for k in ("rgb","q","prev","ticks","instruction")}
    for split,num in (("cal",60),("test",180)):
        files=sorted((source/"prefix"/split).glob("*.npz"))
        assert len(files)==num
        for path in files:
            key=split+"/"+path.stem
            with np.load(path) as hist:
                tick=int(hist["decision"])
                ix=np.where((hist["ticks"]>tick-20)&(hist["ticks"]<=tick))[0]
                assert np.array_equal(hist["ticks"][ix],np.arange(tick-19,tick+1)),key
                for k in sensors:
                    sensors[k].append(str(hist[k]) if k=="instruction" else hist[k][ix])
                initial=str(hist["initial"]);fingerprint=json.loads(str(hist["prefix_hash"]))[str(tick)]
                rows.append(dict(id=key,instruction=str(hist["instruction"]),task=str(hist["task_name"]),mode=str(hist["mode"]),
                                 initial=int(hist["init"]),heldout=bool(hist["heldout"]),decision=tick,prefix=fingerprint))
            manifest[str(path.relative_to(source))]=sha(path)
            outcomes={};actions={}
            for choice in ("carry","decision"):
                p=source/"branches"/split/(path.stem+"_"+choice+".npz")
                with np.load(p) as d:
                    assert str(d["initial"])==initial and json.loads(str(d["prefix_hash"]))[str(tick)]==fingerprint
                    assert str(d["branch"])==choice and str(d["id"])==path.stem
                    actions[choice]=d["actions"][:tick]
                    outcomes[choice]=int(d["goal"])
                manifest[str(p.relative_to(source))]=sha(p)
            assert np.array_equal(actions["carry"],actions["decision"]) and len(actions["carry"])==tick
            goals[key]=outcomes
    assert len(goals)==len(rows)==240
    with (dest/"sensors.npz").open("wb") as f:
        np.savez_compressed(f,**{k:np.stack(v) for k,v in sensors.items()})
    save(dest/"rows.json",rows);save(dest/"goals.json",goals);save(dest/"source_digests.json",manifest)
    save(dest/"calibration.json",{k:v for k,v in goals.items() if k.startswith("cal/")})
    save(dest/"inputs.json",{k:sha(dest/k) for k in ("sensors.npz","rows.json","goals.json","calibration.json","source_digests.json")})


if __name__=="__main__":
    prepare(Path(sys.argv[1]))

