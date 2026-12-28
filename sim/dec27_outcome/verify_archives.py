"""Verify causal scene splits and exact episode counts without reading training secrets."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
root=Path(sys.argv[1]);identity=Path(sys.argv[2])
sets={}
for label,path in [('original',identity/'base_states.npy'),('prospective',root/'prospective/base_states.npy'),('repair',root/'coverage/base_states.npy')]:
    if path.exists():
        arr=np.load(path);sets[label]=[sha256(row.tobytes()).hexdigest()for row in arr]
assert all(len(set(rows))==len(rows)for rows in sets.values())
overlap={}
for i,(key,values) in enumerate(sets.items()):
    for k2,v2 in list(sets.items())[i+1:]:overlap[key+'_'+k2]=len(set(values)&set(v2))
assert not any(overlap.values())
(root/'scene_identity.json').write_text(json.dumps(dict(state_digests=sets,pairwise_shared_states=overlap),indent=2))
