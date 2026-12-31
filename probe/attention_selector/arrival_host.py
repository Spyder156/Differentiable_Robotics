"""Verify the recorded expert/motor pairing; stream only the two missing public stereo frames."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import numpy as np

from protocol import BASE, OUT, HERE, sha, save
from data import read

CAL=Path("/media/raghav/HardDrive1/ActionTokenisation/care_study/motor/foundation/calibration")
SSH=["ssh","-T","-o","BatchMode=yes","-o","ServerAliveInterval=15","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156"]


def main():
    receipt=read(BASE/"goal_fit/source.json");out=OUT/"imitation/arrival";out.mkdir(parents=True,exist_ok=True)
    expected={**receipt["train_files"],**receipt["validation_files"]};request=[]
    for name,checksum in expected.items():
        p=CAL/name;assert sha(p)==checksum
        with np.load(p) as z:
            request.append(dict(file=name,ticks=z["ticks"].tolist(),**{key:hashlib.sha256(z[key].tobytes()).hexdigest() for key in ("rgb","robot","actions")}))
    source=(HERE/"arrival_stream.py").read_text()
    native="OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ARROW_NUM_THREADS=1 python -c "+shlex.quote(source)
    req=[row for row in request if not(out/row["file"]).exists()]
    with subprocess.Popen(SSH+[native],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        proc.stdin.write((json.dumps(req)+"\n").encode());proc.stdin.close()
        for i,line in enumerate(proc.stdout):
            info=json.loads(line);assert info["file"]==req[i]["file"]
            data=proc.stdout.read(info["size"]);assert hashlib.sha256(data).hexdigest()==info["sha"]
            target=out/info["file"];part=target.with_suffix(".part");part.write_bytes(data);part.replace(target)
        if proc.wait()!=0:raise RuntimeError("Public parquet verification or transport failed")
    assert set(p.name for p in out.glob("*.npz"))==set(expected)
    save(out/"verified.json",dict(source_files=expected,arrival_files={name:sha(out/name) for name in expected},
        count=len(expected),ticks=sum(len(r["ticks"])for r in request),producer=sha(HERE/"arrival_stream.py")),True)


if __name__=="__main__":main()
