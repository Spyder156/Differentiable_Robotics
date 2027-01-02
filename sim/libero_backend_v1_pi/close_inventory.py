"""Create a private producer manifest of completed scientific files on the owned worker."""
import hashlib
import json
from pathlib import Path


ROOT=Path("/workspace/libero_backend_v1")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while part:=f.read(4<<20):h.update(part)
    return h.hexdigest()


def keep(path):
    relative=path.relative_to(ROOT)
    parts=relative.parts
    if any(part.startswith(".") or part.endswith((".tmp",".partial",".part",".lock")) for part in parts):return False
    if parts[0]=="native":
        return path.suffix in (".json",".npz",".npy",".gz",".ready") and parts[1]!="scenes"
    if parts[0]=="return_evidence":return path.suffix in (".json",".npz")
    if parts[0]=="source":return len(parts)==2 and path.suffix==".json"
    if parts[0]=="extension":return path.suffix==".json" or parts[1]=="rollins_worker" and path.suffix==".npz"
    if parts[0]=="outputs":
        if any(s.startswith("resume") or s in ("parameters","arrays","initial_ir","native_cache") for s in parts):return False
        return path.suffix in (".json",".jsonl") or path.name=="law.npz"
    return parts[0]=="registry" and path.suffix==".json"


def main():
    files={}
    for folder in ("registry","native","return_evidence","source","outputs","extension"):
        for p in (ROOT/folder).rglob("*"):
            if p.is_file() and keep(p):
                files[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=digest(p))
    return files


if __name__=="__main__":print(json.dumps(main(),sort_keys=True))
