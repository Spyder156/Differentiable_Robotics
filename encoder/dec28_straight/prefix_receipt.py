"""Seal deterministic penultimate buffers separately from their raw image source."""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as src:
        while chunk:=src.read(1<<20):h.update(chunk)
    return path.name,[path.stat().st_size,h.hexdigest()]


def run(root,cache):
    spec=root/'pixel/windows.json';window=json.loads(spec.read_text())['windows']
    files=[cache/f'w{i:05d}.npy' for i in range(len(window))]
    with ThreadPoolExecutor(max_workers=3) as pool:files=dict(pool.map(digest,files))
    assert len(files)==2876 and len({v[0] for v in files.values()})==1
    total=sum(v[0] for v in files.values())
    data=dict(window_manifest=digest(spec)[1][1],count=len(files),bytes=total,files=files,
              reproduction='Source RGB archive, source window order, published DINO weights and cache script reproduce these deterministic first-eleven-block buffers; original pixels and all learned checkpoints are on the HDD.')
    dest=root/'pixel/prefix_buffers.json';tmp=dest.with_suffix('.pending');tmp.write_text(json.dumps(data));tmp.replace(dest);print(total,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cache',type=Path);a=p.parse_args();run(a.root,a.cache)

