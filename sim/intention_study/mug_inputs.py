"""Enroll every archived stock run from the three LIBERO-10 mug instructions."""
import hashlib
import json
from pathlib import Path
import numpy as np

home=Path("/media/raghav/HardDrive1/ActionTokenisation")
source=home/"attention_confirmation"
dest=home/"intention_study/mug_evidence/inputs"
dest.mkdir(exist_ok=True,parents=True)
producer={name:sha for sha,name in (line.split(maxsplit=1) for line in (source/"producer.sha256").read_text().splitlines())}
manifest={}
for task in (4,6,9):
    for layout in (6,21,35,48):
        key=f"10_{task}_{layout}"
        path=source/"native"/f"{key}_stock.npz"
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert producer[str(path.relative_to(source))]==digest
        with np.load(path) as z:
            assert "mug" in str(z["prompt"])
            np.savez(dest/f"{key}.npz",prompt=z["prompt"],actions=z["actions"])
        manifest[key]=dict(producer=digest,tape=hashlib.sha256((dest/f"{key}.npz").read_bytes()).hexdigest())
(dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
