"""Measure longer project-only transfers of public source bytes on the active link."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def read(part):
    prefix="cd /workspace/libero_backend_v1/source/parquet; p=$(ls *.parquet | head -1); "
    block=f'head -c 4194304 "$p"'
    command=["bash","sim/libero_backend_v1_pi/host.sh"]
    expected=subprocess.check_output(command+[prefix+block+" | sha256sum"]).split()[0].decode()
    data=subprocess.check_output(command+[prefix+block],timeout=240)
    actual=hashlib.sha256(data).hexdigest()
    assert actual==expected and len(data)==4194304
    return {"stream":part,"bytes":len(data),"sha256":actual}


if __name__=="__main__":
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(read,range(3)))
    dt=time.monotonic()-start
    receipt={"files":rows,"elapsed":dt,"aggregate_MiB_s":sum(r["bytes"] for r in rows)/(2**20*dt)}
    Path(sys.argv[1]).write_text(json.dumps(receipt,indent=2))
    print(receipt["aggregate_MiB_s"])
