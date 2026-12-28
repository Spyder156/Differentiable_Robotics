"""Compare read-only telemetry and every recorded control with both zero-shot references."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np


def verify(root):
    area=root/"joint_fit";rows={}
    for cond in ("ema_ema","ema_raw"):
        ref=root/"channels/native"/f"spatial_t00_i07_s11_{cond}.npz"
        trial=area/"sentinel"/f"spatial_t00_i07_s11_original_{cond}.npz"
        with np.load(ref) as a,np.load(trial)as b:
            for k in ("start","a","q","img","rgb","frames","raw_plan","ema_plan","end","end_q","end_img","success","steps","grasp","rise","finger","pad","clauses"):
                assert np.array_equal(a[k],b[k]),(cond,k)
            rows[cond]={"steps":int(a["steps"]),"success":bool(a["success"]),"original":hashlib.sha256(ref.read_bytes()).hexdigest(),"reproduction":hashlib.sha256(trial.read_bytes()).hexdigest()}
    p=area/"sentinel.json";p.write_text(json.dumps(rows,indent=2)+"\n")
    (area/"sentinel.complete").write_text(hashlib.sha256(p.read_bytes()).hexdigest()+"\n")

if __name__=="__main__":
    verify(Path(sys.argv[1]))
