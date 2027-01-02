"""Fetch only the locked public LIBERO episodes and verify their original image/action schema."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import os
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT=Path("/workspace/full_pi_pilot/source")
BASE="https://huggingface.co/datasets/physical-intelligence/libero/resolve/a4336d589d589045d1c56423ffdf3b88a0e19b1f/"


def fetch(row):
    import pyarrow.parquet as pq
    idx=int(row["id"])
    folder=ROOT/"parquet"
    folder.mkdir(exist_ok=True)
    name=f"{idx:06d}.parquet"
    path=folder/name
    if not path.exists():
        url=BASE+f"data/chunk-{idx//1000:03d}/episode_"+name
        for attempt in range(6):
            try:
                with urlopen(url,timeout=45) as response,path.with_suffix(".partial").open("wb") as output:
                    while chunk:=response.read(1024*1024):
                        output.write(chunk)
                path.with_suffix(".partial").replace(path)
                break
            except (URLError,TimeoutError,OSError):
                if attempt==5: raise
                time.sleep(min(15,2**attempt))
    table=pq.read_table(path,columns=["task_index","episode_index","frame_index"])
    schema=pq.ParquetFile(path).schema_arrow.names
    assert set(("image","wrist_image","state","actions")).issubset(schema)
    assert set(table["task_index"].to_pylist())=={int(row["task"])}
    assert set(table["episode_index"].to_pylist())=={idx}
    assert table["frame_index"].to_pylist()==list(range(len(table)))
    with path.open("rb") as src:
        digest=sha256()
        while chunk:=src.read(1024*1024):digest.update(chunk)
    return {"id":idx,"task":row["task"],"frames":len(table),"split":row["split"],"file":name,"sha256":digest.hexdigest()}


if __name__=="__main__":
    manifest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"episodes.json"
    rows=json.loads(manifest.read_text())
    assert len({r["id"] for r in rows})==len(rows)
    with ThreadPoolExecutor(max_workers=8) as pool:
        result=[]
        for n,item in enumerate(pool.map(fetch,rows),1):
            result.append(item)
            if n%40==0: print("public episodes verified",n,flush=True)
    tmp=ROOT/"verified.json.tmp"
    tmp.write_text(json.dumps({"revision":BASE,"manifest_sha256":sha256(manifest.read_bytes()).hexdigest(),"episodes":result},indent=2))
    os.replace(tmp,ROOT/"verified.json")
