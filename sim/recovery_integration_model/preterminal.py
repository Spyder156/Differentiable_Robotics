"""Seal all corrected-actuator choices directly from the 45 safe sensor files."""
import json
import time

import numpy as np

from actuator_study import HERE,REMOTE_ROOT
from drive import WORK,grab,json_file,put,remote
from prepare import digest


def run():
    root=WORK+"/same_actuator_preterminal"
    remote(f"mkdir -p {root} && ln -sfn {REMOTE_ROOT}/gates.pt {root}/gates.pt && ln -sfn {REMOTE_ROOT}/source_manifest.json {root}/source_manifest.json")
    spec=json.loads((HERE/"protocol.json").read_text());ids=[r["id"]for r in spec["rows"]if r["split"]=="test"]
    sources=[HERE/"test/sensor"/(uid+".npz")for uid in ids]
    while not all(p.exists()for p in sources):time.sleep(.4)
    fields=("emission","transfer_emission","queue","age","available","times","language","normal_launches","native_controls")
    parsed={name:[]for name in fields};hashes=[]
    for uid,path in zip(ids,sources):
        hashes.append(digest(path))
        with np.load(path)as d:
            assert str(d["id"])==uid
            for name in fields:parsed[name].append(d[name])
    buf=HERE/"preterminal_features.npz";np.savez_compressed(buf,ids=ids,**{k:np.stack(v)for k,v in parsed.items()})
    put(buf,"same_actuator_preterminal/test_features.npz")
    remote(f"cd {root} && PYTHONPATH={WORK}/code OMP_NUM_THREADS=2 python -B {REMOTE_ROOT}/actuator_fit.py predict {root}")
    d=grab("same_actuator_preterminal/decisions.json",HERE/"preterminal_decisions.json")
    # Count only names of fully received sealed files, never opening their terminal fields.
    count=len(list((HERE/"test/sealed").glob("*.npz")))
    json_file(HERE/"preterminal_decision_lock.json",dict(decisions_sha256=d,feature_hash=digest(buf),source_weights_lock=digest(HERE/"weights_lock.json"),
             cases=45,physical_futures_received_out_of_135=count,read_test_payoffs=False,raw_sensor_hashes=hashes))
    print("Sealed",d,"with",count,"native futures received of 135",flush=True)


if __name__=="__main__":run()
