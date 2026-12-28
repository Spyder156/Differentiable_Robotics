"""Original-host confirmation for every originally enrolled long instruction and three familiar sentinels."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

h=Path(sys.argv[1]);out=h/"continuity_acquisition";r=h/"dec29_path_actor/test";(out/"original_inputs").mkdir(exist_ok=True)
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
cases=[("10",t,i,m) for t in (1,5,8) for i in (13,36) for m in ("geometry","fixed")]
cases+=[(s,1,13,m) for s in ("object","spatial","goal") for m in ("geometry","fixed")]
manifest=[]
for s,t,i,m in cases:
    src=r/f"{s}_{t}_{i}_11_{m}.npz";key="original_"+src.stem
    with np.load(src,allow_pickle=False) as f:
        p=out/"original_inputs"/(key+".npz");np.savez_compressed(p,suite=s,task=t,init=i,arm=m,actions=f["action"],states=f["q"],
            start=f["start"],camera=f["camera"],ticks=f["frames"],frames=[digest(x) for x in f["rgb"]],success=f["success"],pulses=False)
    manifest.append(dict(key=key,src=str(src.relative_to(h)),sha=hashlib.sha256(src.read_bytes()).hexdigest()))
(out/"original_protocol.json").write_text(json.dumps({"reason":"Same-host parity check added after the first cross-host start hashes differed. All three original held-out names, both registered starts and both ACT clocks, plus one familiar task per native suite.", "records":manifest},indent=2))
