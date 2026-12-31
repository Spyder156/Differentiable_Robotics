"""Read source parquets without writing to the shared worker and verify matched windows."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import numpy as np

ROOT=Path("/media/raghav/HardDrive1/ActionTokenisation")
OUT=ROOT/"attention_expert"
rows=json.loads((OUT/"windows.json").read_text())
folder=OUT/"source";folder.mkdir(exist_ok=True)
missing=[r for r in rows if not (folder/r["name"]).is_file()]
if missing:
    source=Path(__file__).with_name("prepare.py").read_text()
    cmd="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARROW_NUM_THREADS=1 /usr/local/bin/python -c "+shlex.quote(source)+" - /workspace/aktok/data/libero_full/data"
    ssh=["ssh","-T","-o","BatchMode=yes","-o","ServerAliveInterval=15","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156",cmd]
    with subprocess.Popen(ssh,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        proc.stdin.write(json.dumps(missing).encode());proc.stdin.close()
        with tarfile.open(fileobj=proc.stdout,mode="r|*") as tar:
            for entry,spec in zip(tar,missing):
                if entry.name!=spec["name"] or not entry.isfile():raise ValueError(entry)
                out=folder/entry.name;tmp=out.with_suffix(".part")
                tmp.write_bytes(tar.extractfile(entry).read())
                with np.load(tmp) as z,np.load(ROOT/"care_study/motor/foundation/calibration"/entry.name) as old:
                    assert np.array_equal(z["rgb"][:,-3:],old["rgb"])
                    assert np.array_equal(z["q"][:,-1],old["robot"][:,:8])
                    assert np.array_equal(z["actions"],old["actions"])
                tmp.replace(out)
        if proc.wait()!=0:raise RuntimeError("Remote source read failed")
files={r["name"]:hashlib.sha256((folder/r["name"]).read_bytes()).hexdigest() for r in rows}
(OUT/"source.json").write_text(json.dumps(files,indent=2))
