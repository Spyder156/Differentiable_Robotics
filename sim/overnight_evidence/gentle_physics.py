"""Audit true named object retention, real displacements and sham equality on sealed physics traces."""
import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np

G=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"))/"gentle"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def put(p,x):
    tmp=p.with_suffix(".part");tmp.write_text(json.dumps(x,indent=1,sort_keys=True,allow_nan=False)+"\n");tmp.replace(p)


def stats(a):
    a=np.asarray(a,dtype=float)
    return dict(n=len(a),median=float(np.median(a)),p90=float(np.quantile(a,.90)),maximum=float(max(a)),
                above_150mm=int((a>150).sum()),above_300mm=int((a>300).sum())) if len(a) else dict(n=0)


def facts(f):
    t=f["ticks"]; i=int(f["truth_target"]); pos=f["truth_positions"][:,i]; g=f["truth_grasp"][:,i]
    h=g & (pos[:,2]-f["truth_z0"][i]>=.025); d=int(f["decision"]); on=int(f["retention_onset"]); end=int(f["retention_tick"])
    st=np.zeros_like(h);st[2:]=h[:-2]&h[1:-1]&h[2:]
    prev=np.r_[f["previous"][6],f["actions"][:,6]]
    closed=prev>0; start=int(f["ref_grasp"])-20
    current=lambda tick: bool(tick in t and st[np.searchsorted(t,tick)])
    pre=current(on)
    lim=(t>=on+1)&(t<=end)&closed
    dropped=lim&~h
    lost=bool(np.any(dropped[2:]&dropped[1:-1]&dropped[:-2]))
    no_contact=(lim&~g)
    contact_lost=bool(np.any(no_contact[2:]&no_contact[1:-1]&no_contact[:-2]))
    # The prospective retention class is defined only if the intended object was actually held before intervention.
    eligible=bool(f["opportunity"] and pre and end in t and closed[(t>on)&(t<=end)].all())
    return dict(id=str(f["id"]),group=str(f["group"]),task_name=str(f["task_name"]),split=str(f["split"]),mode=str(f["mode"]),
                target=str(f["truth_objects"][i]),init=int(f["init"]),held_by_decision=bool(st[(t>=start)&(t<=d)].any()),
                held_at_retention=current(end),held_before_pulse=pre,retention_eligible=eligible,reference_opportunity=bool(f["opportunity"]),
                sustained_loss_under_closed_jaw=bool(eligible and lost),bilateral_loss_under_closed_jaw=bool(eligible and contact_lost),
                decision=d,retention_tick=end,retention_onset=on,ref_lift=int(f["ref_lift"]),ref_close=int(f["ref_close"]),
                terminal_tick=int(t[-1]),terminated=bool(f["truth_terminal"]),decision_available=bool(d in t),retention_available=bool(end in t))


def trace(p):
    with np.load(p) as f:
        a=facts(f);i=int(f["truth_target"])
        return a, f["ticks"],f["truth_positions"][:,i],str(f["start"]),f["actions"],f["previous"]


def inventory(stage):
    source=(stage=="source")
    rows=[json.loads(x) for x in (G/("calibration.jsonl" if source else "manifest.jsonl")).read_text().splitlines()]
    groups=collections.defaultdict(list)
    for r in rows:groups[r["group"]].append(r)
    records=[];pairs=[];checks=collections.Counter();files={}
    for group,variants in groups.items():
        label=lambda r:G/"data"/r["split"]/(r["id"]+".npz")
        ref=next(r for r in variants if r["mode"]=="nominal"); p0=label(ref)
        a0,t0,x0,s0,ac0,prev0=trace(p0)
        for r in variants:
            p=label(r);a,t,x,s,ac,prev=trace(p)
            assert s==s0, (group,r["mode"],"reset")
            assert np.array_equal(prev,prev0) and np.array_equal(ac[:min(len(ac),len(ac0))],ac0[:min(len(ac),len(ac0))]),(group,r["mode"],"tape")
            checks["exact_initial_digest"]+=1;checks["exact_applied_common_commands"]+=1
            common,a_ix,b_ix=np.intersect1d(t,t0,return_indices=True)
            delta=(x[a_ix]-x0[b_ix])*1000
            def displacement(landmark):
                selected=delta[common<=landmark]
                return [float(np.linalg.norm(selected[:,:k],axis=1).max()) for k in (2,3)] if len(selected) else [None,None]
            dxy,dxyz=displacement(a["decision"]);rxy,rxyz=displacement(a["retention_tick"])
            a.update(max_xy_to_decision_mm=dxy,max_xyz_to_decision_mm=dxyz,max_xy_to_retention_mm=rxy,max_xyz_to_retention_mm=rxyz,
                     reference_held_by_decision=a0["held_by_decision"],reference_held_at_retention=a0["held_at_retention"])
            if r["mode"]=="sham":
                with np.load(p) as f,np.load(p0) as n:
                    keys=("rgb","wrist","q","ticks","actions","previous","truth_positions","truth_grasp","truth_touch","truth_clauses","truth_terminal")
                    assert all(np.array_equal(n[k],f[k]) for k in keys),group
                checks["identical_sham_entire_trajectory"]+=1
            family=r["mode"].split("_")[0]
            onset=a["ref_close"]-1 if family=="grip" else a["retention_onset"]
            if family in ("grip","retention"):
                k=common<=onset
                assert np.all(delta[k]==0),(group,r["mode"],"prefork")
                with np.load(p) as f,np.load(p0) as n:
                    for key in ("rgb","wrist","q"):
                        assert np.array_equal(f[key][a_ix[k]],n[key][b_ix[k]]),(group,r["mode"],key)
                checks["exact_dual_camera_q_before_perturbation"]+=1
            records.append(a);files[r["id"]]=sha(p)
            pairs.append(dict(mode=r["mode"],group=group,family=family,task_name=r["task_name"],split=r["split"],
                              grip_hurt=a0["held_by_decision"] and not a["held_by_decision"],grip_help=a["held_by_decision"] and not a0["held_by_decision"],
                              ret_eligible=a["retention_eligible"] and a0["retention_eligible"],
                              ret_hurt=a0["held_at_retention"] and not a["held_at_retention"],ret_help=a["held_at_retention"] and not a0["held_at_retention"],
                              xy=rxy if family=="retention" else dxy,xyz=rxyz if family=="retention" else dxyz))
    assert len(records)==len(rows)
    return records,pairs,dict(checks),files


def by_mode(pairs):
    out={}
    for m in sorted({r["mode"] for r in pairs}):
        xs=[r for r in pairs if r["mode"]==m];rr=[r for r in xs if r["ret_eligible"]]
        a=stats([r["xy"] for r in xs if r["xy"] is not None]);b=stats([r["xyz"] for r in xs if r["xyz"] is not None])
        out[m]=dict(all_pairs=len(xs),acquisition_hurt=sum(r["grip_hurt"] for r in xs),acquisition_help=sum(r["grip_help"] for r in xs),
                    retention_opportunities=len(rr),retention_hurt=sum(r["ret_hurt"] for r in rr),retention_help=sum(r["ret_help"] for r in rr),
                    xy_mm=a,xyz_mm=b,small_3d=sum(r["xyz"] is not None and r["xyz"]<=25 for r in xs),
                    admissible=a["n"]==len(xs) and a["median"]<=25 and a["p90"]<=75 and a["above_150mm"]/len(xs)<=.05 and a["maximum"]<=300)
    return out


def main(stage):
    records,pairs,checks,files=inventory(stage); table=by_mode(pairs)
    dest=G/("source_inventory.json" if stage=="source" else "physics_inventory.json")
    put(dest,dict(episodes=records,pairs=pairs,native_checks=checks,by_mode=table,by_split={s:by_mode([r for r in pairs if r["split"]==s]) for s in sorted({r["split"] for r in pairs})},files_sha256=files))
    if stage=="source":
        choice={}
        for fam,key in (("grip","acquisition_hurt"),("retention","retention_hurt")):
            names=[f"{fam}_{j}" for j in range(4) if table[f"{fam}_{j}"]["admissible"]]
            choice[fam]=max(names,key=lambda n:table[n][key]) if names else "nominal"
        put(G/"selection.json",dict(protocol_sha256=sha(G/"protocol.json"),calibration_sha256=sha(G/"calibration.jsonl"),
                  source_inventory_sha256=sha(dest),source_pairs=64,chosen=choice,source_candidates=table))
        print(choice,flush=True)
    print(stage,len(records),checks,flush=True)

if __name__=="__main__":
    import sys
    main(sys.argv[1])
