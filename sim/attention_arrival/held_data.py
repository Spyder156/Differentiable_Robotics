"""Verify and stream only the extra decision-time images for previously excluded demonstrations."""
from pathlib import Path
import hashlib,io,json,shlex,subprocess
import numpy as np

base=Path("/media/raghav/HardDrive1/ActionTokenisation")
source=base/"care_study/motor/foundation/calibration"
dest=base/"attention_arrival/held_demo";dest.mkdir(exist_ok=True)
tasks=set(json.loads((base/"attention_inertia/protocol.json").read_text())["source_public_ids"])
request=[];files=[]
for path in sorted(source.glob("*.npz")):
    if int(path.stem.split("_")[1]) in tasks:continue
    files.append(path.name)
    with np.load(path) as z:
        request.append(dict(file=path.name,ticks=z["ticks"].tolist(),**{k:hashlib.sha256(z[k].tobytes()).hexdigest() for k in ("rgb","robot","actions")}))
assert len(files)==165 and sum(len(r["ticks"]) for r in request)==660
plan=dict(scope="Descriptive held demonstration test; no fitting or native test outcomes used. Evaluate calibrated fresh and stale six-slot revisions on 12 excluded instructions, matched seeds, plus repeat each fresh model with the stale images only while keeping all past commands, task, robot and weights identical. Compare carry, full-path arm error and gripper sign error; report instruction-balanced results, both improved and harmed windows, and actual gripper switches.",files=files)
protocol=dest/"protocol.json"
if protocol.exists():assert json.loads(protocol.read_text())==plan
else:protocol.write_text(json.dumps(plan,indent=2))
producer=Path("probe/attention_selector/arrival_stream.py").read_text()
cmd="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARROW_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -c "+shlex.quote(producer)
ssh=["ssh","-T","-o","BatchMode=yes","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156",cmd]
req=[r for r in request if not (dest/r["file"]).exists()]
if req:
    with subprocess.Popen(ssh,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        proc.stdin.write((json.dumps(req)+"\n").encode());proc.stdin.close()
        for i,line in enumerate(proc.stdout):
            head=json.loads(line);assert head['file']==req[i]['file'];blob=proc.stdout.read(head['size'])
            assert hashlib.sha256(blob).hexdigest()==head['sha']
            out=dest/head["file"];tmp=out.with_suffix(".part");tmp.write_bytes(blob);tmp.replace(out)
        if proc.wait():raise RuntimeError("Source replay failed")
checks={name:hashlib.sha256((dest/name).read_bytes()).hexdigest() for name in files}
(dest/"verified.json").write_text(json.dumps(checks))
