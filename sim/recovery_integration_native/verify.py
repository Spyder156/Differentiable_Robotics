"""Verify matched native histories and command lineage independently of terminal rewards."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from design import ARMS

def file_hash(file):
    digest=hashlib.sha256()
    with file.open("rb")as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()

def trace(f):
    return {k:f[k]for k in ("z","q","a","prev","ticks","launch","proposal","early","late","fork","steps",
             "initial","front_hash","wrist_hash","q_hash","physics","prefix_audit","prefix_controls","actor_sha256")}

def audit(root,split,partial=False):
    proto=json.loads((root/"protocol.json").read_text())
    incoming={r['name']:r['sha']for r in map(json.loads,(root/"transfer.jsonl").read_text().splitlines())}
    out={"completed":0,"required":0,"eligible":{"early":0,"late":0},"nonidentical":[],"files":{},"fresh_proposals":0,"queued_replacements":0}
    for row in proto["rows"]:
        if row["split"]!=split:continue
        out["required"]+=1;ident=row["id"];base=None
        folder=root/split/("sealed" if split=="test" else "branches")
        if not all((folder/f"{ident}_{arm}.npz").exists()for arm in ARMS):
            if partial:continue
            raise FileNotFoundError(ident)
        for arm in ARMS:
            path=folder/f"{ident}_{arm}.npz";sha=file_hash(path);key=str(path.relative_to(root))
            assert sha==incoming[key],key;out["files"][key]=sha
            with np.load(path)as f:d=trace(f)
            T=int(d["steps"])
            assert d['z'].shape==(T,2304) and d["q"].shape==(T,8)
            assert np.arange(T).tolist()==d["ticks"].tolist()
            assert d["a"].shape==(T,7) and np.isfinite(d["z"]).all()
            assert np.array_equal(d["prev"][0],np.zeros(7)) and np.array_equal(d["prev"][1:],d["a"][:-1])
            assert str(d["actor_sha256"])==proto["actor_sha256"]
            assert len(d["launch"])==len(d["proposal"])
            if arm=="carry":
                base=d
                for stage in ("early","late"):
                    t=int(d[stage])
                    if t<0:continue
                    out["eligible"][stage]+=1;assert t%10==5
                    p=root/split/"exposed"/f"{ident}_{stage}.npz"
                    assert file_hash(p)==incoming[str(p.relative_to(root))]
                    with np.load(p)as exposed:
                        idx=d["ticks"][max(0,t-19):t+1]
                        assert int(exposed["cursor"])==5 and int(exposed["launch_tick"])==t-5
                        assert np.array_equal(exposed["ticks"],idx)
                        l=np.where(d["launch"]==t-5)[0][0]
                        assert np.array_equal(exposed["queued"],d["proposal"][l])
                        for k in ("z","q","prev"):assert np.array_equal(exposed[k],d[k][idx])
            fork=int(d["fork"])
            head=(int(d["prefix_controls"])+1)
            mismatch={k:int(np.count_nonzero(d[k][:head]!=base[k][:head]))for k in ("front_hash","wrist_hash","physics","q_hash")}
            if any(mismatch.values()) or str(base["initial"])!=str(d["initial"]):
                out["nonidentical"].append(dict(id=ident,arm=arm,**mismatch))
            n=min(head-1,T);assert np.array_equal(base["a"][:n],d["a"][:n])
            regular=np.arange(0,T,10)
            if fork>=0 and arm.endswith("retry"):regular=regular[regular<fork]
            if fork>=0 and arm.endswith("refresh"):
                regular=np.sort(np.r_[regular,fork]);out["fresh_proposals"]+=1
                j=np.where(d["launch"]==fork)[0][0];count=min(5,T-fork)
                assert np.array_equal(d["a"][fork:fork+count],d["proposal"][j,:count])
                out["queued_replacements"]+=int(np.any(d["a"][fork:fork+count]!=base["a"][fork:fork+count])) if fork+count<=len(base["a"]) else 1
            assert np.array_equal(regular,d["launch"]), (ident,arm,regular,d["launch"])
        out["completed"]+=1
    out["protocol_sha256"]=file_hash(root/"protocol.json");out["allows_partial"]=partial
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("split",choices=["source","test"]);p.add_argument("--partial",action="store_true")
    a=p.parse_args();r=audit(a.root,a.split,a.partial)
    target=a.root/(a.split+(".partial" if a.partial else "")+"_verified.json")
    tmp=target.with_suffix(".part");tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(target)
    print(json.dumps({k:v if k!="nonidentical" else len(v) for k,v in r.items() if k!="files"}))
