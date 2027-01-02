"""Time and hash a bounded actual public data sample over the project's direct SSH path."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    path="p=$(ls /workspace/libero_backend_v1/source/parquet/*.parquet | head -1); head -c 2097152 \"$p\""
    host=["bash","sim/libero_backend_v1_pi/host.sh"]
    expected=subprocess.check_output(host+[path+" | sha256sum"],text=True).split()[0]
    start=time.monotonic()
    material=subprocess.check_output(host+[path],timeout=180)
    elapsed=time.monotonic()-start
    actual=hashlib.sha256(material).hexdigest()
    assert actual==expected and len(material)==2**21
    args.output.write_text(json.dumps(dict(bytes=len(material),seconds=elapsed,MiB_s=2/elapsed,sha256=actual,
                                         route="Direct authenticated SSH from the owned A100 to project machine."),indent=2))
    print(args.output.read_text())
