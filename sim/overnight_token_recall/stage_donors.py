"""Select source-only demonstration histories for a blind temporal-slot control."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def stage(root):
    original=root/"actor"
    dest=root/"encoder_ablation/token_recall/donors";dest.mkdir(parents=True,exist_ok=True)
    design=json.loads((original/"inputs/design.json").read_text())["splits"]
    first={}
    for r in sorted(design["train"],key=lambda x:x["id"]):
        first.setdefault(r["task"],r)
    assert len(first)==30
    selected={r["file"]:r for r in first.values()}
    with tarfile.open(original/"data.tar",mode="r|*") as tar:
        for member in tar:
            name=Path(member.name)
            if name.parent.as_posix()!="encoder_v1c/features_all" or name.name not in selected:continue
            blob=tar.extractfile(member).read()
            with np.load(io.BytesIO(blob)) as f:
                assert int(f["task_index"])==selected[name.name]["task"]
                assert f["trained"].shape[1]==2304
            (dest/name.name).write_bytes(blob)
    manifest=[]
    for name,r in sorted(selected.items()):
        p=dest/name;manifest.append(dict(**r,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(len(manifest),flush=True)


if __name__=="__main__":stage(Path(sys.argv[1]))
