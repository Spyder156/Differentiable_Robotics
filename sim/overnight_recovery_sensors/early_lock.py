"""Seal the early readout before any native test outcome is released."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import numpy as np

from score import read,save,sha


def main(base,what):
    root=base/"sensor_readout/early";n=base/"recovery_early"
    rows=[json.loads(x)for x in (n/"cases.jsonl").read_text().splitlines()]
    fit=[r["id"]for r in rows if r["split"]=="cal"];test=[r["id"]for r in rows if r["split"]=="test"]
    assert len(set(fit))==36 and len(set(test))==54 and not set(fit).intersection(test)
    assert set(read(n/"calibration_goals.json"))==set(fit)
    if what=="weights":
        d=read(root/"audit.json");assert d["source"]==sha(root/"source.npz") and d["pairs"]==36 and len(d["neural"])==6
        assert d["protocol"]==sha(root/"early_protocol.json") and d["code"]==sha(Path(__file__).with_name("early_model.py"))
        assert d["surface_code"]==sha(Path(__file__).with_name("third_model.py"))
        assert len(list(root.glob("*.pt")))==7
        save(root/"weight_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),audit=sha(root/"audit.json"),
               policy_protocol=sha(root/"early_protocol.json"),roster=sha(n/"cases.jsonl"),source_returns=sha(n/"calibration_goals.json"),
               n_source=36,n_blind_test=54,code=d["code"],source_support=d["source"],seen_test_goals=False,
               fitted={f.name:sha(f)for f in sorted(root.iterdir())if f.suffix==".pt" or f.name=="dual.npz"}))
    else:
        d=read(root/"decisions.json")
        assert [r["id"]for r in d["rows"]]==test and d["packet"]==sha(root/"new.npz")
        assert d["primary"]==["linear/exterior_wrist","linear/fingers"] and len(d["models"])==15
        for r in d["rows"]:
            assert set(r["choices"])==set(d["models"])==set(r["utilities"])
            for k,v in r["utilities"].items():assert np.isfinite(v) and r["choices"][k]==int(v>0)
        save(root/"decision_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),decisions_sha256=sha(root/"decisions.json"),
              weight_lock_sha256=sha(root/"weight_lock.json"),n=54,n_source=36,primary=d["primary"],models=d["models"],
              policy_protocol=sha(root/"early_protocol.json"),roster=sha(n/"cases.jsonl"),observations=sha(root/"new.npz"),
              source_returns=sha(n/"calibration_goals.json"),early_test_goals_opened=False))


if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
