"""Record exact tick indices of every repeated-prefix discrepancy, including unused wrist render drift."""
import argparse
import json
from pathlib import Path
import numpy as np

def compare(root,split):
    p=json.loads((root/"protocol.json").read_text());cases=[r for r in p['rows']if r['split']==split]
    folder=root/split/("branches"if split=="source"else"sealed");records=[];observations=0;branches=0
    names=("physics","q_hash","front_hash","wrist_hash")
    for row in cases:
        rid=row["id"]
        with np.load(folder/(rid+"_carry.npz"))as carry:
            base={k:carry[k]for k in (*names,"a","frames","rgb","wrist","initial")}
        for arm in ("early_refresh","late_refresh","early_retry","late_retry"):
            with np.load(folder/(rid+"_"+arm+".npz"))as f:
                n=int(f["prefix_controls"]);fork=int(f['fork']);branches+=1;observations+=n+1
                mismatch={k:np.flatnonzero(f[k][:n+1]!=base[k][:n+1]).tolist()for k in names}
                mismatch['applied']=np.flatnonzero(np.any(f["a"][:n]!=base["a"][:n],axis=1)).tolist()
                if not any(mismatch.values())and str(f["initial"])==str(base["initial"]):continue
                sampled={}
                for side,hashkey in (("rgb","front_hash"),("wrist","wrist_hash")):
                    for t in mismatch[hashkey]:
                        i=np.flatnonzero(f["frames"]==t);j=np.flatnonzero(base["frames"]==t)
                        if not len(i)or not len(j):continue
                        d=np.abs(f[side][i[0]].astype("i2")-base[side][j[0]].astype("i2"))
                        sampled[side+"_"+str(t)]=dict(available_resolution=128,mean_abs_rgb=float(d.mean()),max_abs_rgb=int(d.max()),changed_channels=int(np.count_nonzero(d)))
                records.append(dict(id=rid,arm=arm,decision=fork,compared_observations=n+1,initial_equal=str(f["initial"])==str(base["initial"]),
                                    ticks=mismatch,relative_wrist_ticks=[int(t-fork)for t in mismatch['wrist_hash']]if fork>=0 else [],
                                    wrist_at_decision=fork in mismatch['wrist_hash'],sampled_film_differences=sampled))
    summary=dict(branches=branches,compared_observations=observations,affected_branches=len(records),affected_cases=len({r["id"]for r in records}),
        mismatch_ticks={k:sum(len(r["ticks"][k])for r in records)for k in (*names,"applied")},
        wrist_at_decision=sum(r["wrist_at_decision"]for r in records),bad_starts=sum(not r["initial_equal"]for r in records))
    dest=root/(split+"_prefix_ticks.json");dest.write_text(json.dumps(dict(summary=summary,records=records),indent=2)+"\n")
    print(json.dumps(summary))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("root",type=Path);ap.add_argument("split",choices=["source","test"]);a=ap.parse_args();compare(a.root,a.split)
