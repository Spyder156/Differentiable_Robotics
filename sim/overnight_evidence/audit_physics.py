"""Repeat true scene resets for held-out/layout checks and verify minimal physical changes on native hardware."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from collect import R,Physical,get_env,shift,digest,pack
from scipy.spatial.transform import Rotation

def one(group,rows,src,c):
    poses=[];signature=[];requested=[];qstates=[]
    for row in rows:
        e,o,lang=get_env(src["suite"],src["task"],row["init"])
        try:
            phy=Physical(e,c["object"]);v=shift(row);o=phy.settle(v);im,wr,q=pack(o)
            xyz=np.array([phy.d.get_joint_qpos(j).copy() for j in phy.joints]);finger=digest(e.get_sim_state(),phy.d.qacc_warmstart,phy.d.ctrl,im,wr,q)
            with np.load(R/"data"/row["split"]/(row["id"]+".npz")) as f:match=finger==str(f["start"])
            qstates.append(q);poses.append(xyz);signature.append(match);requested.append(v);ix=phy.index
        finally:e.close()
    base=poses[0];out=[]
    for row,pose,same,v,q in zip(rows,poses,signature,requested,qstates):
        actual=(pose[ix,:3]-base[ix,:3])*1000;other=np.arange(len(base))!=ix
        drift=np.linalg.norm(pose[other,:3]-base[other,:3],axis=1)*1000
        out.append(dict(id=row["id"],mode=row["mode"],reset_digest_matches=same,requested_xy_mm=(v*1000).tolist(),actual_xyz_mm=actual.tolist(),other_max_mm=float(drift.max()) if len(drift) else 0.,
                        intended_xy_error_mm=float(np.linalg.norm(actual[:2]-1000*v)),robot_initial_delta=float(np.max(np.abs(q-qstates[0])))))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int);p.add_argument("--shards",type=int,default=2);a=p.parse_args()
    target=R/"initial_audit";target.mkdir(exist_ok=True)
    src={s["key"]:s for s in json.loads((R/"protocol.json").read_text())["sources"]}
    groups={}
    for line in (R/"manifest.jsonl").read_text().splitlines():
        r=json.loads(line)
        # One prelisted start for every held-out source tape and named object phase in each generalization split, plus all three physical modes.
        if r["split"] not in ("newtask","newlayout") or r["init"] not in (3,26) or r["mode"] not in ("nominal","offset_near","offset_far"):continue
        groups.setdefault(r["group"],[]).append(r)
    for i,(g,rr) in enumerate(sorted(groups.items())):
        if i%a.shards!=a.shard:continue
        path=target/(g+".json")
        if path.exists():continue
        row=rr[0];s=src[row["case"]];c=s["targets"][row["target_idx"]];rr.sort(key=lambda x:("nominal","offset_near","offset_far").index(x["mode"]))
        records=one(g,rr,s,c);tmp=path.with_suffix(".part");tmp.write_text(json.dumps(records,indent=2)+"\n");tmp.replace(path)
    print("COMPLETE",a.shard,flush=True)
if __name__=="__main__":main()
