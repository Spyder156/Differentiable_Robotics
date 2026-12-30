"""Exogenous clocks calibrated on six independently observed source instructions."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def sources(root,mode,seed,steps,qualification):
    base=root/"qualification"/str(steps)/"tapes"/f"{mode}_{seed}_live"
    return [base/(c["id"]+".json") for c in qualification]


def receipt(files,case,mode,seed,clock):
    rows=[]
    for path in files:
        row=json.loads(path.read_text())
        assert not row.get("no_completed_interval"),row
        ds=row["durations"]
        assert ds and all(3<=d<=20 for d in ds)
        rows.append(dict(id=row["id"],sha256=row["source_sha256"],durations=ds,steps=row["steps"],calls=len(ds)+1))
    mu=sum((Fraction(sum(r["durations"]),len(r["durations"])) for r in rows),Fraction())/len(rows)
    paid=np.mean([r["calls"]/r["steps"] for r in rows])
    # Same neutral timing pattern for nominal vs shifted physical copies of one start.
    key=f"fair-source-cadence-v1|{case['suite']}|{case['task']}|{case['init']}|{seed}|{mode}|{clock}"
    return dict(kind=clock,sources=rows,mean_numerator=mu.numerator,mean_denominator=mu.denominator,
                task_balanced_mean_complete_duration=float(mu),task_balanced_paid_calls_per_100=float(100*paid),
                total_completed_intervals=sum(len(r["durations"]) for r in rows),rng_key=hashlib.sha256(key.encode()).hexdigest())


def pattern(rc,cycles=256):
    if rc["kind"]=="source_mean":
        n,d=rc["mean_numerator"],rc["mean_denominator"]
        endpoints=[(2*k*n+d)//(2*d) for k in range(cycles+1)]
        return np.diff(endpoints).tolist()
    rng=np.random.default_rng(int(rc["rng_key"][:16],16))
    arrays=[np.asarray(x["durations"]) for x in rc["sources"]]
    queues=[[] for x in arrays];out=[]
    while len(out)<cycles:
        for i in rng.permutation(len(arrays)):
            if not queues[i]:
                queues[i]=rng.permutation(arrays[i]).tolist()
            out.append(queues[i].pop())
    return out
