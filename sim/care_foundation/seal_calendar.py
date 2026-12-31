"""Export only pre-target intervention times from the selected calibration head."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root=Path(sys.argv[1])
selection=json.loads((root/"selection.json").read_text())
ranks=json.loads((root/"turn_calibration.json").read_text())
entry=min(ranks,key=lambda r:r[0])
assert entry[1]==selection["turn"]
arm=entry[0][-1]
paths=sorted((root/"calibration"/arm).glob("*.npz"))
assert len(paths)==40
tapes={};digests={}
for path in paths:
    with np.load(path) as z:choices=z["windows"].tolist()
    assert choices and set(choices)<=set((4,5,6))
    key=path.stem.rsplit("_i",1)[0]
    tapes[key]=choices
    digests[key]=hashlib.sha256(path.read_bytes()).hexdigest()
(root/"calendar_tapes.json").write_text(json.dumps(dict(arm=arm,tapes=tapes,calibration_sha=digests),indent=2))
