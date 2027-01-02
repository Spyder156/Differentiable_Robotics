"""Resume bounded direct transfers of model leaves to the project HDD."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import zlib

import numpy as np


STUDY = Path(os.environ.get("AKTOK_ARCHIVE","/media/raghav/HardDrive1/ActionTokenisation"))/"libero_backend_v1/pi"
OUTPUT = STUDY/"outputs"
BLOCK = 32 << 20
ORDER = (2048,512,128)
FILENAME = re.compile(r"[0-9a-f]{32}\.bin")


def snapshot_receipts():
    baseline_only = (STUDY / "baseline_only.json").is_file()
    for step in ORDER:
        for mode in (("stock",) if baseline_only else ("stock", "turn")):
            receipt = OUTPUT / mode / f"step{step:06d}" / "receipt.json"
            if receipt.exists():
                yield (0 if step == 2048 else ORDER.index(step) + 1), receipt
    cost = OUTPUT / "native_cost_return/supervised.json"
    if cost.exists() and not baseline_only:
        matched = json.loads(cost.read_text())
        step = int(matched["actual_supervised_updates"])
        checkpoint = OUTPUT / "stock" / f"step{step:06d}"
        assert step > 2048 and checkpoint.relative_to(STUDY).as_posix() == matched["base"]
        receipt = checkpoint / "receipt.json"
        if receipt.exists():
            assert hashlib.sha256(receipt.read_bytes()).hexdigest() == matched["base_receipt_sha256"]
            yield 3, receipt


def candidates():
    candidates = {}
    for p in sorted((OUTPUT/"random/s11").glob("*.json")):
        for leaf in json.loads(p.read_text()).get("leaves",{}).values():
            assert FILENAME.fullmatch(leaf["name"])
            dest = p.parent/"arrays"/leaf["name"]
            candidates[dest] = (1, int(leaf["bytes"]), leaf["sha256"])
    for priority, receipt in snapshot_receipts():
        for leaf in json.loads(receipt.read_text())["leaves"].values():
            if not leaf.get("delta_bytes"):
                continue
            assert FILENAME.fullmatch(leaf["name"])
            dest = receipt.parent / "parameters" / (leaf["name"] + ".z")
            candidates[dest] = (priority, int(leaf["delta_bytes"]), None)
    return candidates


def transfer(item):
    dest, (priority, size, sha) = item
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix+".incoming")
    offset = partial.stat().st_size if partial.exists() else 0
    amount = min(BLOCK, size-offset)
    remote = "/workspace/libero_backend_v1/"+dest.relative_to(STUDY).as_posix()
    command = (f"cd /workspace/libero_backend_v1 && bash code/job.sh archive dd if={remote} "
               f"iflag=skip_bytes,count_bytes skip={offset} count={amount} bs=1048576 status=none")
    # A failed or truncated download never advances a committed file offset.
    payload = subprocess.check_output(["bash","sim/libero_backend_v1_pi/host.sh",command], timeout=240)
    if len(payload) != amount:
        raise IOError(f"Truncated block of {dest.name}: {len(payload)}/{amount}")
    with partial.open("ab") as out:
        out.write(payload)
    if partial.stat().st_size == size:
        if sha:
            h = hashlib.sha256()
            with partial.open("rb") as stream:
                while block := stream.read(8<<20):
                    h.update(block)
            if h.hexdigest()!=sha:
                partial.rename(partial.with_suffix(".mismatch"))
                raise ValueError(f"Initializer hash differed: {dest.name}")
        partial.replace(dest)


def verify_checkpoint(receipt):
    doc=json.loads(receipt.read_text())
    marker=receipt.parent/"hdd_restore.json"
    if marker.exists():return
    leaves=doc["leaves"]
    rows=[]
    for leaf in leaves.values():
        base=OUTPUT/"random/s11/arrays"/leaf["name"]
        delta=receipt.parent/"parameters"/(leaf["name"]+".z")
        if not base.exists() or (leaf.get("delta_bytes") and not delta.exists()):
            return
        rows.append((leaf,base,delta))
    for leaf,base,delta in rows:
        original=np.memmap(base,dtype=np.uint8,mode="r")
        assert hashlib.sha256(original).hexdigest()==leaf["sha256"]
        if not leaf.get("delta_bytes"):
            assert leaf["sha256"]==leaf["final_sha256"]
            continue
        off=0; h=hashlib.sha256(); dec=zlib.decompressobj()
        with delta.open("rb") as stream:
            while payload:=stream.read(1<<20):
                while payload:
                    segment=dec.decompress(payload,8<<20)
                    payload=dec.unconsumed_tail
                    if segment:
                        raw=np.frombuffer(segment,dtype=np.uint8)
                        h.update(original[off:off+len(raw)]^raw)
                        off+=len(raw)
        assert dec.eof and off==len(original) and h.hexdigest()==leaf["final_sha256"]
    marker.write_text(json.dumps(dict(leaf_count=len(rows),receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
                                     bytes=sum(l["bytes"] for l,_,_ in rows)),indent=2))


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        while not (STUDY/"archive.stop").exists() and not (STUDY/"worker/retired.json").exists():
            all_files=candidates()
            todo=[(p,v) for p,v in all_files.items() if not p.exists()]
            def order(item):
                p,(priority,size,_)=item
                return (priority, size, p.as_posix())
            todo.sort(key=order)
            if shutil.disk_usage(STUDY).free < 25*(1<<30):
                time.sleep(30)
                continue
            results=[pool.submit(transfer,item) for item in todo[:3]]
            for res in results:
                try:res.result()
                except (OSError,ValueError,subprocess.SubprocessError) as err:
                    print(type(err).__name__,str(err),flush=True)
                    time.sleep(3)
            for _, receipt in snapshot_receipts():
                verify_checkpoint(receipt)
            if not todo:time.sleep(12)


if __name__=="__main__":
    main()
