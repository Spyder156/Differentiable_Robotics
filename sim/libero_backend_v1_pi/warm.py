"""Measure reset and exact archived source-fork reproducibility using independent engines."""
import json
import os

import numpy as np

from native_env import ROOT,start,signature,write
from rollin import replay


def run():
    folder=ROOT/"extension/rollins"
    row=next(r for r in json.loads((folder/"manifest.json").read_text())["eligible"] if r["case_id"]=="spatial_t00_i16")
    with np.load(folder/(row["case_id"]+".npz"), allow_pickle=False) as tape:
        expected=tape["initial"].tolist()
    records=[]
    settings=[("default",False),("default",True),("0",True),("0",True)]
    for hash_seed,prewarm in settings:
        if hash_seed=="default":os.environ.pop("PYTHONHASHSEED",None)
        else:os.environ["PYTHONHASHSEED"]=hash_seed
        env=start(33211)
        try:
            if prewarm:env.fresh_reset("spatial",0,21)
            repeats=[]
            for i in range(3):
                obs=env.fresh_reset("spatial",0,16)
                current=signature(env,obs)
                repeats.append(dict(attempt=i+1,signatures=current,equal=[a==b for a,b in zip(current,expected)]))
            record=dict(prewarm=prewarm,hash_seed=hash_seed,repeats=repeats)
            try:
                _,cut=replay(env,folder,row,15)
                record.update(strict_success=True,strict_fork_tick=cut)
            except (ValueError,AssertionError) as err:
                record.update(strict_success=False,strict_error=str(err))
            records.append(record)
        finally:
            env.close()
        write(ROOT/"extension/reset_warmup.json",dict(source=row["case_id"],expected=expected,records=records,
              protocol="Three independent fresh resets of source layout16 per engine, fixed off-roster spatial0 layout21 warm-up if indicated; original tape assertions intact."))
    assert records[-1]["repeats"][0]["signatures"]==records[-2]["repeats"][0]["signatures"],"Same-worker warmed reset changed"


if __name__=="__main__":run()
