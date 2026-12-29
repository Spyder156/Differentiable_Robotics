"""Share a checksum-verified read-only anonymous file with local simulator clients."""
import argparse
import hashlib
import os
from pathlib import Path
import signal
import sys
import time

def receive(path, expected, seconds):
    handle = os.memfd_create("matched-dual-camera", os.MFD_CLOEXEC)
    digest = hashlib.sha256()
    with os.fdopen(os.dup(handle), "wb") as stream:
        while True:
            chunk = sys.stdin.buffer.read(2**20)
            if not chunk:
                break
            digest.update(chunk)
            stream.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("received file differs from source digest")
    os.fchmod(handle, 0o400)
    linked = Path(f"/proc/{os.getpid()}/fd/{handle}")
    temp = path.with_suffix(".loading")
    temp.symlink_to(linked)
    temp.replace(path)
    print(digest.hexdigest(), flush=True)
    time.sleep(seconds)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("sha")
    p.add_argument("--seconds", type=int, default=7200)
    a = p.parse_args()
    receive(a.dest, a.sha, a.seconds)
