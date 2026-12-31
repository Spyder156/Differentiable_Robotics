"""Check costs and paired tasks for the fixed-density five-control experiment."""
import argparse
import json
from pathlib import Path

import numpy as np



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--confirmation",action="store_true")
    parser.add_argument("--calendar",action="store_true")
    parser.add_argument("--split",choices=("test","reserve","noise"))
    args=parser.parse_args()
    arms=["fixed5","turn","state"] + (["task_schedule"] if args.calendar else [])
    root=args.root
    protocol=json.loads((root/"protocol.json").read_text())
    protocol["splits"]["reserve"]=protocol["reserve"]
    protocol["splits"]["noise"]=protocol["reserve"]
    rng=np.random.default_rng(5002)
    reviews={}
    splits=(args.split,) if args.split else ("test","reserve")
    if args.confirmation:
        protocol["splits"]["confirmation"]=json.loads((root/"confirmation.json").read_text())["layouts"]
        splits=("confirmation",)
    for split in splits:
        rows=[]
        for suite in protocol["suites"]:
            for task in protocol["tasks"]:
                for layout in protocol["splits"][split]:
                    tag=f"{suite}_t{task}_i{layout}.npz"
                    case=dict(name=tag,suite=suite,task=task,layout=layout,arms={})
                    initial=None
                    for arm in arms:
                        fname=root/"allocation"/split/arm/tag
                        if split=="confirmation" and arm=="fixed5" and not fname.exists():
                            fname=root/"outputs"/split/arm/tag
                        with np.load(fname) as f:
                            signature=f["initial"].tolist()
                            if initial is None:initial=signature
                            assert signature==initial
                            n=int(f["steps"]); starts=f["starts"].tolist() if "starts" in f else list(range(0,n,5))
                            assert n==len(f["actions"]) and len(starts)==int(f["calls"])
                            for b in range(0,n,10):
                                actual=[t-b for t in starts if b<=t<b+10]
                                assert actual[0]==0 and len(actual)<=2
                                if b+10<=n:assert len(actual)==2
                                if len(actual)==2:assert actual[1] in (4,5,6)
                            if arm=="fixed5":assert starts==list(range(0,n,5))
                            case["arms"][arm]=dict(success=int(f["success"]),steps=n,calls=len(starts),
                                    early=int((f["windows"]==4).sum()) if "windows" in f else 0,late=int((f["windows"]==6).sum()) if "windows" in f else 0)
                    rows.append(case)
        summary={}
        for arm in arms:
            summary[arm]={k:sum(r["arms"][arm][k] for r in rows) for k in rows[0]["arms"][arm]}
        pairs={}
        contrasts=[("turn","fixed5"),("turn","state"),("state","fixed5")]
        if args.calendar:contrasts.extend([("turn","task_schedule"),("task_schedule","fixed5")])
        for arm,control in contrasts:
            delta=np.asarray([r["arms"][arm]["success"]-r["arms"][control]["success"] for r in rows])
            by_task=delta.reshape(40,-1).mean(-1)
            draws=rng.choice(by_task,(10000,40),replace=True).mean(-1)
            pairs[arm+"-"+control]=dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                delta_pp=float(100*delta.mean()),ci95_pp=(100*np.quantile(draws,[.025,.975])).tolist())
        reviews[split]=dict(n=len(rows),summary=summary,contrasts=pairs,rows=rows)
    output="confirmation_audit.json" if args.confirmation else (args.split+"_audit.json" if args.split else "audit.json")
    (root/"allocation"/output).write_text(json.dumps(reviews,indent=2))
    print(json.dumps({s:{k:v for k,v in r.items() if k!="rows"} for s,r in reviews.items()},indent=2))


if __name__=="__main__":
    main()
