"""Clocked native twins reveal when the disturbance reaches each observable sensor."""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
from gentle_physics import G,put,sha

SPEC={"scope":"Prospective paired sensitivity analysis, frozen before source selection. Compare each selected physical arm to its own native nominal using exact matched control ticks. Sensor threshold crossing is descriptive and has privileged access to its nominal twin. No trained observer receives twin differences, native positions, contact or condition.",
      "landmarks":"Grip: first affected command at source close-1 to acquisition decision. Post-lift: source first grasped rise+3 through the before-open retention landmark. Elapsed seconds refer to control at 20 Hz.",
      "visual":"At least 1% pixels in a native 128x128 view differ in some channel by >5 intensity units. Also record any non-identical pixel.",
      "proprio":"At least 1 mm Euclidean end-effector position difference or 1 mm maximum absolute change in two individual finger joints, each assessed separately.",
      "physics":"At least 5 mm Euclidean intended object position difference, change in true named bilateral grasp, or change in elevated named held bit.",
      "denominators":"Report first threshold time limited to the observable interval, with separate reached/total counts. For unchanged and changed named event outcomes, and for familiar/unseen instruction. Tests at identical nominal and sham starts should show zero differences across the monitored window."}


def first(t,b,onset):
    idx=np.flatnonzero(b)
    return int(t[idx[0]]-onset) if len(idx) else None


def summarize(rows):
    res={}
    for name in ("exterior_any_pixel","wrist_any_pixel","exterior_1percent","wrist_1percent","arm_1mm","finger_1mm","object_5mm","bilateral","held"):
        a=[r[name] for r in rows if r[name] is not None]
        res[name]=dict(detected=len(a),denominator=len(rows),p50_seconds=float(np.median(a)/20) if a else None,
                       p10_p90_seconds=(np.quantile(a,[.1,.9])/20).tolist() if a else None)
    return res


def main(stage):
    protocol=G/"observability_protocol.json"
    if stage=="register":
        assert not (G/"selection.json").exists(),"source selection was already sealed"
        if protocol.exists():assert json.loads(protocol.read_text())==SPEC
        else:put(protocol,SPEC)
        return
    assert json.loads(protocol.read_text())==SPEC
    info=json.loads((G/"physics_inventory.json").read_text())["episodes"];groups=collections.defaultdict(dict)
    for r in info:groups[r["group"]][r["mode"]]=r
    results=[]
    for group,rows in sorted(groups.items()):
        ref=rows["nominal"];lookup=lambda r:G/"data"/r["split"]/(r["id"]+".npz")
        names=("ticks","rgb","wrist","q","truth_positions","truth_grasp","truth_z0","truth_target")
        with np.load(lookup(ref)) as f:n={k:f[k] for k in names}
        i=int(n["truth_target"])
        for m in ("sham","grip_selected","retention_selected"):
            r=rows[m];dur=m=="retention_selected";onset=r["retention_onset"] if dur else r["ref_close"]-1
            until=r["retention_tick"] if dur else r["decision"]
            with np.load(lookup(r)) as f:
                t,i1,i2=np.intersect1d(n["ticks"],f["ticks"],return_indices=True)
                sel=(t>=onset)&(t<=until);t=t[sel];j=i1[sel];k=i2[sel]
                q=f["q"][k]-n["q"][j]
                pos=f["truth_positions"][k,i];base=n["truth_positions"][j,i]
                own=f["truth_grasp"][k,i];common=n["truth_grasp"][j,i]
                held=own&(pos[:,2]-f["truth_z0"][i]>=.025);held0=common&(base[:,2]-n["truth_z0"][i]>=.025)
                lead=dict(group=group,task=r["task_name"],split=r["split"],mode=m,onset=onset,until=until,observations=len(t),
                          conditionally_eligible=(r["retention_eligible"] and ref["retention_eligible"]) if dur else (r["decision_available"] and ref["decision_available"]),
                          changed=(r["held_at_retention"]!=ref["held_at_retention"]) if dur else (r["held_by_decision"]!=ref["held_by_decision"]),
                          arm_1mm=first(t,np.linalg.norm(q[:,:3],axis=-1)>=.001,onset),
                          finger_1mm=first(t,np.max(abs(q[:,6:8]),axis=-1)>=.001,onset),object_5mm=first(t,np.linalg.norm(pos-base,axis=-1)>=.005,onset),
                          bilateral=first(t,own!=common,onset),held=first(t,held!=held0,onset))
                for view,label in (("rgb","exterior"),("wrist","wrist")):
                    delta=abs(f[view][k].astype(np.int16)-n[view][j].astype(np.int16)).max(-1)
                    lead[label+"_any_pixel"]=first(t,(delta!=0).any((1,2)),onset)
                    lead[label+"_1percent"]=first(t,(delta>5).mean((1,2))>=.01,onset)
                results.append(lead)
    fields={}
    for m in ("sham","grip_selected","retention_selected"):
        for s in ("all","newtask","newlayout"):
            rs=[r for r in results if r["mode"]==m and (s=="all" or r["split"]==s)]
            for condition,rows in (("all",rs),("eligible_changed",[r for r in rs if r["changed"] and r["conditionally_eligible"]]),("eligible_unchanged",[r for r in rs if not r["changed"] and r["conditionally_eligible"]])):
                fields["/".join((m,s,condition))]=summarize(rows)
    assert all(x["detected"]==0 for x in fields["sham/all/all"].values())
    put(G/"visibility.json",dict(protocol_sha256=sha(protocol),twin_first_crossing=results,summaries=fields))

if __name__=="__main__":main(sys.argv[1])
