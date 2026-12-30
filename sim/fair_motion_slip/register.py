import hashlib
import json
from pathlib import Path

root=Path("/workspace/fair_slip")
teacher=Path("/workspace/fair_teacher")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

fixed={"turn":"ae188a3d714975b0fbb33f3108d69228d8df51ff5d52d2fcc2d140920659b29a",
       "direct":"640432dea48bb7dc59515796641b0b1b34321aa3c236ce691e78904ab98ec073"}
assert all(digest(teacher/(m+".pt"))==value for m,value in fixed.items())
protocol=json.loads(Path("/workspace/fair_reference/protocol.json").read_text())
cases=[c["id"] for c in protocol["final"]["cases"] if c["suite"] in ("object","spatial")]
assert len(set(cases))==40
rec=dict(observer=fixed,thresholds=digest(teacher/"thresholds.json"),cases=cases,
         source={k:digest(root/k) for k in ("physics.py","run.py","deploy.py","protocol.json","verify.py")})
path=root/"registration.json"
if path.exists():
    assert json.loads(path.read_text())==rec
else:
    path.write_text(json.dumps(rec,indent=2)+"\n")

