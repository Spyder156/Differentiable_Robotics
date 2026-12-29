"""Audit exact scores and bind both independent observed histories to the sealed decisions."""
from datetime import datetime,timezone
import hashlib
from pathlib import Path
import sys

import numpy as np

from score import read,save,sha


def main(base,stage):
    p=base/"sensor_readout/timing";native=base/"recovery_timing";early=base/"recovery_early"
    if stage=="weights":
        audit=read(p/"audit.json"); models=audit["models"]
        assert len(models)==9 and set(t["parameters"]for t in models.values())=={666949}
        assert audit["source_cases"]==36 and sha(p/"source.npz")==audit["source"]
        assert audit["code"]==sha(Path(__file__).with_name("timing_model.py")) and audit["study"]==sha(p/"timing_protocol.json")
        assert all(t["gradient"]["analytical_gradient_max_absolute_error"]<3e-7 for t in models.values())
        assert len(list(p.glob("*.pt")))==10
        save(p/"weight_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),audit=sha(p/"audit.json"),
             source=sha(p/"source.npz"),source_terminal_triplets=sha(native/"calibration_goals.json"),n_source=36,
             threshold=0,temperature_multiplier=3,api=audit["api"],code=audit["code"],policy_protocol=audit["study"],
             early_or_timing_test_outcomes_accessed_by_fitter=False,
             checkpoints={f.name:sha(f)for f in sorted(p.glob("*.pt"))}))
    else:
        d=read(p/"decisions.json")
        with np.load(p/"new.npz")as data:ids=data["ids"].tolist()
        assert len(set(ids))==54 and [r["id"]for r in d["rows"]]==ids
        assert d["packet"]==sha(p/"new.npz") and set(d["models"])=={"angle_true","direct_true","angle_intact","magnitude_true"}
        lookup={};columns=("rgb","wrist","q","prev","ticks")
        for row in d["rows"]:
            key=row["id"];sensors={}
            for label,folder in (("early",early),("late",native)):
                path=folder/"exposed"/(key+".npz")
                with np.load(path)as f:
                    info={k:hashlib.sha256(np.ascontiguousarray(f[k]).tobytes()).hexdigest()for k in columns}
                    info.update(instruction=str(f["instruction"]),decision_tick=int(f["decision"]),file_sha256=sha(path))
                sensors[label]=info
            lookup[key]=sensors
            for k in d["models"]:
                e,l=row["early_utilities"][k],row["late_utilities"][k]
                assert np.isfinite(e+l) and row["choices"][k]==("early_retry" if e>0 else "late_retry" if l>0 else "carry")
                assert np.isclose(e,np.mean(row["per_seed"][k]["early"])) and np.isclose(l,np.mean(row["per_seed"][k]["late"]))
        save(p/"causal_lookup.json",dict(order=columns,convention="SHA256 of contiguous raw array bytes independently for each key; exact language and decision tick supplied separately",rows=lookup))
        save(p/"decision_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),n=54,decisions_sha256=sha(p/"decisions.json"),
             weight_lock_sha256=sha(p/"weight_lock.json"),causal_lookup_sha256=sha(p/"causal_lookup.json"),primary=d["primary"],models=d["models"],
             source_calibration_sha256=sha(native/"calibration_goals.json"),sensor_packet=sha(p/"new.npz"),
             separately_measured_maximum_retries_per_episode=1,new_branch_outcomes_accessed=False))


if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
