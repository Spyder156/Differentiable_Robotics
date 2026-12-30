"""Exact expected-call comparisons from prospectively capped native trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


BUDGETS=(4,8,12,16,20)
DESCRIPTION = {
    "caps":"Abort when the earned policy requests a query beyond the integer limit K. All earlier native actions and observations equal those of the actually executed uncapped policy. A task that has not succeeded before this cutoff is scored 0. Thus paid=min(K,actual calls), success=achieved goal and actual calls<=K.",
    "equal_means":"For each available common case cohort estimate the cost and success under all integer caps. At each common expected expenditure of 4,8,12,16,20 actual calls per episode, interpolate between adjacent integer limits. This corresponds to randomizing an episode's cap before reset, independently of its instruction, outcome, geometry and observations. It compares exactly equal empirical expected calls; the mixture fraction is a secondary descriptive target-distribution estimate, not tuned or deployed as a source-calibrated policy.",
    "bootstrap":"Resample whole instructions 5000 times, retaining all of their common initializations, physical signs and trained seeds. Recompute both interpolations in every resample. A requested budget above a policy's mean uncapped calls is outside support; report number of supported bootstrap replicates.",
    "sample":"Same matched cases, seeds, scenario and checkpoint across comparisons; different suite horizons only compared within same case cohort. Raw official uncapped goals and paid requests are the primary outcome."
}


def curve(paid,goals):
    paid=np.asarray(paid,int);goals=np.asarray(goals,int)
    caps=np.arange(paid.max()+1)
    costs=np.minimum(paid[:,None],caps).mean(0)
    vals=(goals[:,None]*(paid[:,None]<=caps)).mean(0)
    return caps,costs,vals


def rate(paid,goals,budget):
    caps,costs,values=curve(paid,goals)
    if budget>costs[-1]+1e-10:
        return None
    right=min(np.searchsorted(costs,budget,side="left"),len(costs)-1)
    left=max(right-1,0)
    fraction=(budget-costs[left])/(costs[right]-costs[left]) if costs[right]>costs[left] else 0.
    return dict(lower_cap=int(caps[left]),upper_cap=int(caps[right]),upper_probability=float(fraction),
                expected_calls=float((1-fraction)*costs[left]+fraction*costs[right]),
                success=float((1-fraction)*values[left]+fraction*values[right]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dest",type=Path)
    path=p.parse_args().dest
    text=json.dumps(dict(common_mean_calls=BUDGETS,**DESCRIPTION),indent=2)+"\n"
    if path.exists():assert path.read_text()==text
    path.write_text(text)
