"""Only acknowledge exact native files durably received on the HDD; avoid touching other scratch."""
import hashlib,json,re,sys
from pathlib import Path
r=Path(sys.argv[1]);done=r/'.acknowledged';known=set(done.read_text().splitlines()) if done.exists() else set()
new=[]
for p in (r/'receipts').glob('*.json'):
    meta=json.loads(p.read_text());n=meta['filename']
    if not re.fullmatch(r'(spatial|object|goal|10|90)_\d+_\d+_(11|22)_(direct|innovation|zero|fresh|open)_[01]\.npz',n):raise ValueError('Unexpected transfer path')
    f=r/'native'/n
    if n in known or not f.exists():continue
    with f.open('rb') as stream:
        if f.stat().st_size!=meta['bytes'] or hashlib.file_digest(stream,'sha256').hexdigest()!=meta['sha256']:raise ValueError('Native evidence hash mismatch')
    new.append(n)
if new:
    with done.open('a') as f:f.write('\n'.join(new)+'\n')
# Retrying an acknowledgement after a connection drop is safe.
(r/'.confirmed').write_text('\n'.join(sorted(known|set(new)))+'\n' if (known or new) else '')
