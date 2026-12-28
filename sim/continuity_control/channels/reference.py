"""Reproduce both coherent canonical action paths with the audit-only recorder enabled."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np


def verify(root):
    study=root/"channels";rows={}
    for old,new in [("ema","ema_ema"),("raw","raw_raw")]:
        source=root/"native"/f"spatial_t00_i10_s11_smooth_{old}.npz"
        replica=study/"sentinel"/f"spatial_t00_i10_s11_{new}.npz"
        with np.load(source)as a,np.load(replica)as b:
            for field in ("start","a","q","img","rgb","frames","end","end_img","end_q","success","steps"):
                assert np.array_equal(a[field],b[field]),(new,field)
            rows[new]={"reference":hashlib.sha256(source.read_bytes()).hexdigest(),"replica":hashlib.sha256(replica.read_bytes()).hexdigest(),
                       "steps":int(a["steps"]),"success":int(a["success"])}
    receipt=study/"sentinel.json";receipt.write_text(json.dumps(rows,indent=2)+"\n")
    (study/"sentinel.complete").write_text(hashlib.sha256(receipt.read_bytes()).hexdigest()+"\n")
if __name__=="__main__":
    verify(Path(sys.argv[1]))
