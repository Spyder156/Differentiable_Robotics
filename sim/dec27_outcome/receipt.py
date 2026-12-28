"""Verify document, source and native archive completeness before releasing the scratch worker."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
root=Path(sys.argv[1]);src=Path(__file__).parent;hashes={}
for f in sorted(src.iterdir()):
    if not f.is_file():continue
    backup=root/'code'/f.name;backup.write_bytes(f.read_bytes())
    hashes[f.name]=sha256(backup.read_bytes()).hexdigest()
(root/'code/source_manifest.json').write_text(json.dumps(hashes,indent=2))
counts={}
for folder,pattern,expected in [('native','*.npz',252),('extra/native','*.npz',48),('placements/forks','*.json',32),('ground_placement/forks','*.json',16),('prospective/prefixes','*.json',96),('coverage/train','*.json',80),('coverage/validation','*.json',32),('coverage/test','*.json',96),('repr_native','*.npz',80),('repr_corrected','*.npz',112),('unified','*.npz',48)]:
    fs=sorted((root/folder).glob(pattern));assert len(fs)==expected,(folder,len(fs));counts[folder]=len(fs)
    for p in fs:
        if p.suffix=='.npz':
            with np.load(p) as obj:
                for k in obj.files:_=obj[k].shape
        else:
            parent=json.loads(p.read_text())
            assert np.asarray(parent['success']).shape==(3,2)
            with np.load(p.with_suffix('.npz')) as obj:assert obj['rgb'].shape==(32,128,128,3)
            with np.load(p.with_name(p.stem+'_terminal.npz')) as obj:assert obj['rgb'].shape==(3,128,128,3)
docs=['index.html','chronology.html','placements/viewer.html','prospective/report.html','coverage/report.html']
assert all((root/d).stat().st_size>400 for d in docs)
with np.load(root/'prospective/seed11_planes.npz') as a:
    assert a['standalone_geometry_plane'].shape==(96,2,16,2)
    assert a['rgb'].shape==(96,16,128,128,3)
(root/'science_receipt.json').write_text(json.dumps(dict(physical_counts=counts,manipulation_branch_executions_excluding_original_archives=3*sum(counts[k]for k in ['placements/forks','ground_placement/forks','prospective/prefixes','coverage/train','coverage/validation','coverage/test']),source_files=len(hashes),documents=docs,layout_overlap=json.loads((root/'scene_identity.json').read_text())['pairwise_shared_states']),indent=2))
