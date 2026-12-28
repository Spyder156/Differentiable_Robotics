"""Compare native recordings to independent file digests from the producing worker."""
import hashlib
import json
import sys
from pathlib import Path

root=Path(sys.argv[1])
pairs={'continuity_foundation/live':342,'continuity_medium/live':140,'continuity_medium/natural':100}
records={}
for entry in sys.stdin:
    checksum,name=entry.rstrip().split(maxsplit=1)
    p=Path(name)
    if p.parent.as_posix() not in pairs or name in records:raise ValueError(name)
    local=root/p
    if hashlib.sha256(local.read_bytes()).hexdigest()!=checksum:raise ValueError('Transfer checksum differs '+name)
    records[name]=checksum
counts={prefix:sum(Path(k).parent.as_posix()==prefix for k in records) for prefix in pairs}
assert counts==pairs,(counts,pairs)
out=root/'continuity_study'
(out/'remote_digests.json').write_text(json.dumps(records,indent=2))
(out/'recording_verification.json').write_text(json.dumps(dict(native=counts,source='Independent file read on the producing RunPod and on local HDD',hash_manifest=hashlib.sha256((out/'remote_digests.json').read_bytes()).hexdigest()),indent=2))
print('Verified all',sum(counts.values()),'native execution records')
