"""Stream public expert decision-time frames from existing parquet; no remote files are written."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.transform import Rotation


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def state(q,t):
    angular=(Rotation.from_rotvec(q[t,3:6])*Rotation.from_rotvec(q[t-1,3:6]).inv()).as_rotvec()
    return np.r_[q[t],q[t,:3]-q[t-1,:3],angular,abs(q[t,6]-q[t,7])-abs(q[t-1,6]-q[t-1,7])].astype("f")


def main():
    source=Path("/workspace/aktok/data/libero_full/data");request=json.loads(sys.stdin.readline())
    for row in request:
        file=row["file"];eid=int(Path(file).stem.split("_")[2])
        p=source/f"chunk-{eid//1000:03d}"/f"episode_{eid:06d}.parquet"
        d=pq.read_table(p,columns=["image","wrist_image","state","actions"],use_threads=False).to_pydict()
        q=np.asarray(d["state"],"f");actions=np.asarray(d["actions"],"f")
        def cameras(t):
            return np.stack([np.asarray(Image.open(io.BytesIO(d[name][t]["bytes"])).convert("RGB").resize((64,64),Image.Resampling.BICUBIC)) for name in ("image","wrist_image")])
        ticks=row["ticks"]
        assert digest(np.stack([np.stack([cameras(t-4),cameras(t-2),cameras(t)]) for t in ticks]))==row["rgb"]
        assert digest(np.stack([state(q,t) for t in ticks]))==row["robot"]
        assert digest(np.stack([actions[t:t+10] for t in ticks]))==row["actions"]
        future=np.stack([np.stack([cameras(t+2),cameras(t+4)]) for t in ticks])
        robot=np.stack([state(q,t+4) for t in ticks])
        buf=io.BytesIO();np.savez_compressed(buf,arrival_rgb=future,robot=robot,ticks=np.array(ticks)+4)
        payload=buf.getvalue()
        out=sys.stdout.buffer;out.write((json.dumps(dict(file=file,size=len(payload),sha=hashlib.sha256(payload).hexdigest()))+"\n").encode());out.write(payload);out.flush()


if __name__=="__main__":main()
