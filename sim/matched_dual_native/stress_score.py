"""Certify named-object displacement, identical prefixes and real task returns."""
import argparse
import json
from pathlib import Path
import numpy as np
from score import check, sha, counts
from lineage import differing


def main(root):
    dest=root/"displacement"
    spec=json.loads((dest/"stress_protocol.json").read_text())
    reg={c["id"]:c for c in spec["cases"]}
    transfer={r["name"]:r["sha256"]for r in map(json.loads,(dest/"transfer.jsonl").read_text().splitlines())}
    rows=[];digests={}
    for path in sorted((dest/"trials").glob("*/*.npz")):
        key=str(path.relative_to(dest))
        if key not in transfer:continue
        r=check(dest,path,transfer);case=reg[r["id"]];tag=r["tag"]
        assert tag in spec["modes"]
        nominal=root/"trials"/tag/(case["nominal"]+".npz")
        with np.load(path) as x,np.load(nominal)as y:
            receipt=json.loads(str(x["shift_receipt"]));assert receipt["dy"]==case["dy"]
            assert receipt["preaction_tick"]==22 and receipt["first_changed_observation"]==23
            assert receipt["pose_rotation_unchanged"] and receipt["velocity_unchanged"]
            actual=np.asarray(receipt["immediately_after"])-np.asarray(receipt["before"])
            assert np.allclose(actual,[0,case["dy"],0],atol=1e-10)
            target=int(x["terminals"][0]);assert receipt["target"]==x["objects"][target]
            assert np.array_equal(x["terminals"],y["terminals"])
            target23=x["pos"][23,target]
            assert np.allclose(target23,receipt["measured_next"],atol=1e-7)
            obs_delta=target23-y["pos"][23,target]
            start_equal=x["start"].tolist()==y["start"].tolist()
            pre={k:differing(x[k][:23],y[k][:23])for k in ("a","q","front","wrist","img","wrist_img")}
            pre["object_position"]=differing(x["pos"][:23],y["pos"][:23])
            tr=x["launch"];ref=y["launch"]
            new=tr[(tr>=25)&(tr<=35)];old=ref[(ref>=25)&(ref<=35)]
            assert len(new)==len(old)==1
            n=min(int(x["steps"]),int(y["steps"]))
            idx=differing(x["a"][23:n],y["a"][23:n])
            r.update(nominal_native_path=str(nominal.relative_to(root)),nominal_sha=sha(nominal),
                     strict_prefix=start_equal and all(v is None for v in pre.values()),prefix_fields=pre,
                     matched_start=start_equal,move_sign=case["dy"],target=receipt["target"],
                     native_grasp_before=receipt["grasp_before"],native_touch_before=receipt["touching_before"],
                     immediately_applied_mm=(1000*actual).tolist(),observed_relative_nominal_mm=(1000*obs_delta).tolist(),
                     nominal_success=int(y["success"]),first_postshift_launch=int(new[0]),
                     nominal_launch=int(old[0]),first_postshift_change_in_command=None if idx is None else idx+23,
                     exterior_changed_at_23=str(x["img"][23])!=str(y["img"][23]),
                     wrist_changed_at_23=str(x["wrist_img"][23])!=str(y["wrist_img"][23]))
            rows.append(r);digests[key]=r["sha256"]
    modes={};comps={}
    for tag in spec["modes"]:
        group=[r for r in rows if r["tag"]==tag]
        if not group:continue
        diff=np.array([r["first_postshift_launch"]-r["nominal_launch"] for r in group])
        modes[tag]=dict(**counts(group),nominal_goals=sum(r["nominal_success"]for r in group),
                        strict_prefixes=sum(r["strict_prefix"]for r in group),earlier=int((diff<0).sum()),
                        same=int((diff==0).sum()),later=int((diff>0).sum()),shift_response_ticks=diff.tolist(),
                        positive=[sum(r["success"] for r in group if r["move_sign"]>0),sum(r["move_sign"]>0 for r in group)],
                        negative=[sum(r["success"] for r in group if r["move_sign"]<0),sum(r["move_sign"]<0 for r in group)])
    mapping={(r["tag"],r["id"]):r for r in rows}
    for a,b in (("mature_turn_11","mature_direct_11"),("mature_turn_11","mature_fixed_11"),("mature_direct_11","mature_fixed_11")):
        keys=sorted([idx for idx in reg if (a,idx)in mapping and (b,idx)in mapping])
        if not keys:continue
        delta=np.array([mapping[a,k]["success"]-mapping[b,k]["success"]for k in keys])
        tasks=sorted({reg[k]["nominal"]for k in keys})
        S=np.array([sum(z for z,k in zip(delta,keys)if reg[k]["nominal"]==t)for t in tasks])
        C=np.array([sum(reg[k]["nominal"]==t for k in keys)for t in tasks])
        draw=np.random.default_rng(347).integers(len(tasks),size=(10000,len(tasks)))
        ci=100*np.quantile(S[draw].sum(1)/C[draw].sum(1),[.025,.975])
        comps[a+"_minus_"+b]=dict(n=len(keys),gains=int((delta>0).sum()),losses=int((delta<0).sum()),
                                  delta_pp=100*float(delta.mean()),paired_task_95_pp=ci.tolist())
    report=dict(physical_rollouts=len(rows),expected=36,source_protocol=sha(dest/"stress_protocol.json"),modes=modes,
                pairwise=comps,hashes=digests,rows=rows)
    path=dest/"native_scores.json";tmp=path.with_suffix(".part");tmp.write_text(json.dumps(report,indent=2)+"\n");tmp.replace(path)
    if len(rows)==36:
        assert set(mapping)=={(tag,c)for tag in spec["modes"]for c in reg}
        (dest/"complete.json").write_text(json.dumps(dict(registered=36,verified=36,source_protocol=report["source_protocol"],
            scores_sha256=sha(path),strict_prefixes=sum(r["strict_prefix"]for r in rows),outcomes=modes),indent=2)+"\n")
    print(len(rows),{k:v["goals"]for k,v in modes.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
