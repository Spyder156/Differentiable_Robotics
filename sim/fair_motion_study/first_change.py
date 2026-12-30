"""Measure what a genuinely different request does in the following four simulated controls."""
import json
from pathlib import Path

import numpy as np


def measure(live, other):
    with np.load(live) as a, np.load(other) as b:
        def cuts(z):
            key = next(k for k in ("launch", "starts", "start") if k in z)
            return z[key]
        def actions(z):
            return z["a"] if "a" in z else z["action"]
        aa, ab = actions(a), actions(b)
        qa, qb = a["q"], b["q"]
        n = min(len(aa), len(ab))
        times = np.arange(n)
        da, db = np.isin(times, cuts(a)), np.isin(times, cuts(b))
        changed = np.flatnonzero(da != db)
        row = dict(file=live.name, goal=[int(a["success"]), int(b["success"])],
                   until_either_ends=n, different_calls=len(changed),
                   coincident_calls=int((da & db).sum()), first=None)
        if not len(changed):
            return row
        t = int(changed[0])
        row.update(first=t, equal_commands_before=bool(np.array_equal(aa[:t], ab[:t])),
                   equal_state_through_decision=bool(np.array_equal(qa[:t+1], qb[:t+1])),
                   renewed_by="geometric" if da[t] else "comparison",
                   arm_command_mae=float(abs(aa[t,:6]-ab[t,:6]).mean()),
                   jaw_command_disagrees=bool((aa[t,6]>0)!=(ab[t,6]>0)))
        if t+4 < min(len(qa),len(qb)):
            row["wrist_mm_after_four"] = float(1000*np.linalg.norm(qa[t+4,:3]-qb[t+4,:3]))
        return row


def write(root):
    paths={
        "Original INERTIA timing": ("native/final/9600/trials/turn_11_live","native/final/9600/trials/turn_11_donor","*.npz","",""),
        "Source-calibrated INERTIA timing": ("native/native_rate/final/9600/trials/turn_11_live","native/native_rate/final/9600/trials/turn_11_donor","*.npz","",""),
        "Released motor with geometric timing": ("teacher/target","teacher/target","*_nominal_turn.npz","_turn.npz","_donor.npz"),
        "Released motor with geometric versus fixed timing": ("teacher/target","teacher/target","*_nominal_turn.npz","_turn.npz","_fixed.npz"),
        "Upstream miniature with geometric timing": ("pi_mini/native/step9600_seed11","pi_mini/native/step9600_seed11","*_nominal_turn_live.npz","_turn_live.npz","_turn_donor.npz"),
    }
    groups={}
    dest=root/"overview"; cache=dest/"first_change_rows.json"
    stored=json.loads(cache.read_text()) if cache.exists() else {}
    for name,(left,right,pattern,suffix,replacement) in paths.items():
        rows=stored.setdefault(name,{})
        for path in sorted((root/left).glob(pattern)):
            peer=root/right/(path.name.removesuffix(suffix)+replacement if suffix else path.name)
            if path.name not in rows and peer.exists():
                rows[path.name]=measure(path,peer)
        rs=list(rows.values())
        diff=[r for r in rs if r["first"] is not None]
        exact=[r for r in diff if r["equal_commands_before"] and r["equal_state_through_decision"]]
        displacement=[r["wrist_mm_after_four"] for r in exact if "wrist_mm_after_four" in r]
        union=sum(r["coincident_calls"]+r["different_calls"] for r in rs)
        def median(xs):
            return float(np.median(xs)) if xs else None
        groups[name]=dict(pairs=len(rs),schedule_differs=len(diff),strict_physical_prefix=len(exact),
                          median_first_tick=median([r["first"] for r in exact]),
                          identical_calendar_until_either_ends=len(rs)-len(diff),
                          fraction_calls_coincident=sum(r["coincident_calls"] for r in rs)/union if union else None,
                          median_arm_command_difference=median([r["arm_command_mae"] for r in exact]),
                          differing_first_jaw_commands=sum(r["jaw_command_disagrees"] for r in exact),
                          four_tick_observed=len(displacement),median_wrist_separation_mm=median(displacement),
                          whole_goals_differ=sum(r["goal"][0]!=r["goal"][1] for r in rs))
    for path,payload in ((cache,stored),(dest/"first_change.json",groups)):
        tmp=path.with_suffix(".part");tmp.write_text(json.dumps(payload,indent=2)+"\n");tmp.replace(path)


if __name__=="__main__":
    import sys
    write(Path(sys.argv[1]))

