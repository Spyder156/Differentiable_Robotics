"""Identify any sensor or action divergence before the clocks actually chose different schedules."""
import argparse
import json
from pathlib import Path

import numpy as np


PAIRS=(("reward_fixed_turn_11","constant6_11"),("reward_fixed_direct_11","constant6_11"),("fixed_11","constant6_11"),("turn_11","turn_11_at10"),("direct_11","direct_11_at10"),
       ("reward_fixed_turn_11","reward_fixed_direct_11"),("reward_fixed_turn_11","fixed_11"),("reward_fixed_direct_11","fixed_11"),
       ("reward_final100_turn_11","reward_final100_direct_11"),("reward_own_turn_11","turn_11"),("reward_own_direct_11","direct_11"),
       ("strong_turn_11","strong_fixed_11"),("strong_direct_11","strong_fixed_11"),("strong_turn_11","strong_direct_11"))


def differing(x,y):
    if x.ndim>1:
        diff=(x!=y).reshape(len(x),-1).any(1) if len(x) else []
    else:
        diff=x!=y
    idx=np.flatnonzero(diff)
    return int(idx[0]) if len(idx) else None


def compare(a,b):
    with np.load(a) as x,np.load(b) as y:
        n=min(int(x["steps"]),int(y["steps"]))
        launch1=x["launch"];launch2=y["launch"]
        events=np.flatnonzero(np.isin(np.arange(n),launch1)!=np.isin(np.arange(n),launch2))
        end=int(events[0]) if len(events) else n
        k=min(n,end+1)
        q0=x["start"].tolist();q1=y["start"].tolist()
        sensors={field:differing(x[field][:k],y[field][:k]) for field in ("q","img","wrist_img")}
        commands=differing(x["a"][:end],y["a"][:end])
        first_diff=differing(x["a"][:n],y["a"][:n])
        return dict(id=a.stem,common_actions=n,compared_actions_before_clock=end,initial_equal=q0==q1,
                    first_schedule_difference=int(events[0]) if len(events) else None,
                    first_applied_difference=first_diff,preclock_action_difference=commands,
                    first_sensor_difference_before_or_at_election=sensors,
                    same_end=x["end"].tolist()==y["end"].tolist(),qa_matched=commands is None and
                    all(v is None for v in sensors.values()) and q0==q1,success=[int(x["success"]),int(y["success"])])


def summarize(root):
    cache=root/"lineage";cache.mkdir(exist_ok=True)
    report={}
    for pair in PAIRS:
        a,b=pair
        af=root/"trials"/a;bf=root/"trials"/b
        label=a+"__"+b
        folder=cache/label;folder.mkdir(exist_ok=True)
        rows=[]
        for path in sorted(af.glob("*_i12.npz")):
            twin=bf/path.name
            if not twin.exists():
                continue
            marker=folder/(path.stem+".json")
            if not marker.exists():
                row=compare(path,twin)
                tmp=marker.with_suffix(".part");tmp.write_text(json.dumps(row)+"\n");tmp.replace(marker)
            rows.append(json.loads(marker.read_text()))
        if not rows:
            continue
        ok=[r for r in rows if r["qa_matched"]]
        report[label]=dict(arms=pair,pairs=len(rows),strict_start_and_causal_prefix_matches=len(ok),
            early_command_mismatch=sum(r["preclock_action_difference"] is not None for r in rows),
            current_camera_or_proprio_mismatch=sum(any(v is not None for v in r["first_sensor_difference_before_or_at_election"].values()) for r in rows),
            ever_elected_different=sum(r["first_schedule_difference"] is not None for r in rows),
            ever_applied_different=sum(r["first_applied_difference"] is not None for r in rows),
            strict_goals=np.array([r["success"] for r in ok],int).reshape(-1,2).sum(0).tolist(),rows=rows)
    dest=root/"lineage_audit.json";tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(report,indent=2)+"\n");tmp.replace(dest)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);summarize(p.parse_args().root)
