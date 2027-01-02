"""Qualify each enrolled historical teacher against the finished isolated runtime."""
from pathlib import Path
import json

from benchmark.qualify_bank import certify
from benchmark.rollin import replay
from benchmark.rollin_control import check,choose
from native_env import ROOT,start,write


if __name__=="__main__":
    assert json.loads((ROOT/"native/paired_reset.ready").read_text())["qualified"]
    bank=ROOT/"extension/rollins"
    targets=choose(json.loads((bank/"manifest.json").read_text())["eligible"])
    env=start(33212)
    try:
        env.fresh_reset("spatial",0,21)
        results=[]
        for row in targets:
            try:
                _,t=replay(env,bank,row,15)
                results.append(dict(case=row["case_id"],passed=True,cut=t))
            except (ValueError,AssertionError) as err:
                results.append(dict(case=row["case_id"],passed=False,discrepancy=str(err)))
        write(ROOT/"extension/original_source_checks.json",results)
        if all(r["passed"] for r in results):
            chosen=bank
        else:
            chosen=ROOT/"extension/rollins_worker"
            certify(env,bank,chosen,selected={r["case_id"] for r in targets})
        done=check(env,chosen,ROOT/"extension/control")
        write(ROOT/"extension/source_bank_end.json",dict(historical_bank=str(bank),qualified_bank=str(chosen),
              selected=[r["case_id"] for r in targets],tested=len(done),records=done))
    finally:
        env.close()
