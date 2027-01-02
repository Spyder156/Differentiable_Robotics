"""Check exact historical layout-16 signatures after a fixed, independent renderer warm-up."""
import json
from pathlib import Path
import numpy as np

from native_env import ROOT,start,signature,write
from rollin import replay


def run():
    folder=ROOT/"extension/rollins"
    row=next(r for r in json.loads((folder/"manifest.json").read_text())["eligible"] if r["case_id"]=="spatial_t00_i16")
    with np.load(folder/(row["case_id"]+".npz"), allow_pickle=False) as tape:
        expected=tape["initial"].tolist()
    records=[]
    for prewarm in (False,True):
        env=start(33211)
        try:
            if prewarm:env.fresh_reset("spatial",0,21)
            repeats=[]
            for i in range(2):
                obs=env.fresh_reset("spatial",0,16)
                current=signature(env,obs)
                repeats.append(dict(attempt=i+1,signatures=current,equal=[a==b for a,b in zip(current,expected)]))
            # Original public replay helper and its strict stereo/robot comparisons.
            obs,cut=replay(env,folder,row,15)
            records.append(dict(prewarm=prewarm,repeats=repeats,strict_fork_tick=cut))
        finally:
            env.close()
    write(ROOT/"extension/reset_warmup.json",dict(source=row["case_id"],expected=expected,records=records,
        protocol="Before every scored engine, create one unscored official spatial task 0, layout 21 reset; then always fresh-reset each registered scored start."))
    assert all(records[1]["repeats"][0]["equal"])


if __name__=="__main__":run()
