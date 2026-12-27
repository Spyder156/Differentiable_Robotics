"""Release only this experiment's already mirrored, matching native record files."""
import hashlib,json,sys
from pathlib import Path
folder=Path(sys.argv[1]);digest=sys.argv[2]
if folder.parent!=Path('current_results') or not (folder/'complete.json').exists():raise ValueError('Not an experiment spool')
meta=json.loads((folder/'complete.json').read_text());assert meta['weight']==digest and len(meta['records'])==32
for rel,expected in meta['records'].items():
    p=folder/rel
    if p.parent.parent!=folder or p.suffix!='.npz' or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError(p)
for rel in meta['records']:(folder/rel).unlink()
p=Path('active.pt');assert hashlib.sha256(p.read_bytes()).hexdigest()==digest;p.unlink()

