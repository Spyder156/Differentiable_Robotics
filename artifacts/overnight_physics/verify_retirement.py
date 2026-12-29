"""Re-query only this study's paid workers and check their lifecycle receipts."""
import argparse
import collections
import datetime as dt
import json
from pathlib import Path
import re
import subprocess


def verify(root, helper):
    protected_id="irm18g4r43vnmm"
    account=json.loads((root/"resource_receipts.json").read_text())
    workers=account["workers"]
    owned=[w["id"] for w in workers]
    assert all(w["retired"] for w in workers)
    assert len(owned)==len(set(owned))==10 and protected_id not in owned
    assert all(re.fullmatch("[a-z0-9]+",v) for v in owned)
    ledger=collections.defaultdict(list)
    for line in (root.parent/"runpod_ledger.log").read_text().splitlines():
        fields=line.split()
        if len(fields)>=3 and fields[2] in owned and fields[1] in {"CREATE","TERMINATE"}:
            ledger[fields[2]].append((fields[1],fields[0]))
    for k in owned:
        assert [name for name, stamp in ledger[k]]==["CREATE","TERMINATE"],k
    ids=owned+[protected_id]
    query="query { "+" ".join(f'p{i}: pod(input: {{podId:"{k}"}}) {{ id desiredStatus }}' for i,k in enumerate(ids))+" }"
    response=subprocess.run(["bash",str(helper),query],capture_output=True,text=True,check=True)
    payload=json.loads(response.stdout)
    assert not payload.get("errors"),"RunPod failed the scoped lifecycle query"
    states=[payload["data"][f"p{i}"] for i in range(len(ids))]
    assert all(v is None for v in states[:-1]),"An owned worker is still present"
    assert states[-1]=={"id":protected_id,"desiredStatus":"RUNNING"},states[-1]
    result=dict(queried_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                protected_running=states[-1],absent_owned=owned,ledger=dict(ledger),
                dedicated_worker_hours=account["worker_hours"])
    (root/"final_retirement_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Confirmed {len(owned)} absent workers, ten paired ledger receipts and protected original RUNNING.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--helper",type=Path,default=Path("probe/rp.sh"))
    args=parser.parse_args()
    verify(args.root,args.helper)

