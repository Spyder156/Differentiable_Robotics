"""Seal each model family and all conditional temporal decisions before endpoint release."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import sys

import numpy as np

from score import read,save,sha


def run(base,mode,phase):
    p=base/"sensor_readout"/("timing_"+mode);known=base/"sensor_readout/timing"
    expected=60 if mode=="union"else 36
    if phase=="weights":
        audit=read(p/"audit.json");assert audit["mode"]==mode and audit["n_source"]==expected
        assert sha(p/"source.npz")==audit["source"] and sha(p/"extension_protocol.json")==audit["protocol"] and audit["model_code"]==sha(Path(__file__).with_name("extensions.py"))
        assert set(v["parameter_count"]for v in audit["fits"].values())=={666949}
        assert len(audit["fits"])==(9 if mode=="union" else 6)
        with np.load(p/"source.npz")as d: ids=d["ids"].tolist();r=d["returns"]
        assert len(set(ids))==expected and r.shape==(expected,3)
        rewards=read(base/"recovery_timing/calibration_goals.json")
        if mode=="union":rewards.update(read(base/"recovery_surprise/calibration_goals.json"))
        assert set(rewards)==set(ids)
        assert np.array_equal(r,[[rewards[k][b]for b in ("early_retry","late_retry","carry")]for k in ids])
        save(p/"weight_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),mode=mode,n_source=expected,
                 protocol=sha(p/"extension_protocol.json"),source=sha(p/"source.npz"),model_code=audit["model_code"],
                 parent_prospective=sha(known/"decision_lock.json"),audit=sha(p/"audit.json"),
                 test_outcomes_received=False,weights={f.name:sha(f)for f in sorted(p.glob("*.pt"))}))
    else:
        dd=read(p/"decisions.json");nn=90 if mode=="union"else 54
        with np.load(p/"new.npz")as d:ids=d["ids"].tolist()
        assert len(set(ids))==nn and ids==[r["id"]for r in dd["rows"]] and sha(p/"new.npz")==dd["packet"]
        orig=read(known/"decisions.json");assert ids[:54]==[r["id"]for r in orig["rows"]]
        if mode=="union":
            extra=[json.loads(s)["id"]for s in (base/"recovery_surprise/cases.jsonl").read_text().splitlines()if json.loads(s)["split"]=="test"]
            assert len(extra)==36 and ids[54:]==extra
        models=set(dd["models"])
        assert models==({"angle_intact","angle_true","direct_true","magnitude_true"}if mode=="union"else {"angle_true","direct_true"})
        for row in dd["rows"]:
            for k in models:
                e,l=row["early_utilities"][k],row["late_utilities"][k]
                assert np.isfinite(e+l) and row["choices"][k]==("early_retry" if e>0 else "late_retry"if l>0 else "carry")
                assert np.isclose(e,np.mean(row["per_seed"][k]["early"])) and np.isclose(l,np.mean(row["per_seed"][k]["late"]))
        save(p/"decision_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),n=nn,mode=mode,n_source=expected,
               reused=54,new=nn-54,weight_lock_sha256=sha(p/"weight_lock.json"),decisions_sha256=sha(p/"decisions.json"),
               parent_decisions=sha(known/"decision_lock.json"),mode_names=sorted(models),input_fields=dd["packet"],
               held_out_native_summaries_or_futures_seen_by_fitter=False))


if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
