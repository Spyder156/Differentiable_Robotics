"""Score the prospectively locked visual and finger readouts on the early opportunity."""
import json
from pathlib import Path
import sys

import numpy as np

from third_recovery_score import inspect_native, read, sha


def main(study):
    root=study/"encoder_ablation/recovery_early"
    source=root/"test"
    model=study/"encoder_ablation/sensor_readout/early"
    decision_file=model/"decisions.json"
    lock_file=model/"decision_lock.json"
    assert read(lock_file)["decisions_sha256"]==sha(decision_file)
    cases=[json.loads(v) for v in (source/"cases.jsonl").read_text().splitlines()]
    cal=[json.loads(v) for v in (root/"cal/cases.jsonl").read_text().splitlines()]
    assert len(cal)==36 and len(cases)==54 and not {v["id"] for v in cases}&{v["id"] for v in cal}
    records=read(decision_file)["rows"]
    choices={r["id"]:r["choices"] for r in records}
    utilities={r["id"]:r["utilities"] for r in records}
    assert len(choices)==len(records)==len(utilities)==54
    assert all(set(v["choices"])==set(v["utilities"]) for v in records)
    for key,outputs in utilities.items():
        for model,value in outputs.items():
            assert np.isfinite(value) and type(choices[key][model]) in (bool,int) and choices[key][model] in (0,1)
            assert choices[key][model]==(value>0)
    result=inspect_native(root,cases,choices,utilities,"linear/exterior_wrist","linear/fingers",lock_file,
                          precontact=True,source=source)
    print(json.dumps(result["groups"]["all"]["primary_vs_comparator"],indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))

