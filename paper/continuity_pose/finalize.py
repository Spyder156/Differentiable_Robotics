"""Check the native physical receipts against the host and bundle the reader and source evidence."""
import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from analysis import analyze, sha
from viewer import build


def package(root):
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-i",
           str(Path.home()/".runpod/ssh/runpodctl-ssh-key"), "-p", "28201", "root@213.173.110.156"]
    remote = """python -c 'import hashlib,json;from pathlib import Path;r=Path("/tmp/continuity_pose");d={v["file"]:v["sha256"] for p in (r/"drained").glob("*.json") for v in [json.loads(p.read_text())]};d.update({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/"outbox").glob("*.npz")});print(json.dumps(d))'"""
    hashes = json.loads(subprocess.check_output(ssh+[remote], text=True))
    assert len(hashes) == 44 and all(sha(root/"native"/k) == v for k, v in hashes.items())
    (root/"remote_integrity.json").write_text(json.dumps(hashes, indent=2)+"\n")
    src = root/"source_measurements"
    src.mkdir(exist_ok=True)
    for t in sorted((root/"templates").glob("*.npz")):
        with np.load(t) as f:
            name = str(f["src"])+"__normal.npz"
        shutil.copyfile(root.parent/"continuity_acquisition/result"/name, src/name)
    assert len(list(src.glob("*.npz"))) == 8
    d = analyze(root)
    build(root)
    code = root/"code"
    code.mkdir(exist_ok=True)
    for f in Path(__file__).parent.iterdir():
        if f.is_file() and f.suffix in (".py", ".sh", ".html"):
            shutil.copyfile(f,code/f.name)
    repo = Path(__file__).resolve().parents[2]
    dependencies = {"paper/continuity_grip/live.py":"original_actor/live.py",
                    "paper/continuity_grip/server.py":"original_actor/server.py",
                    "paper/continuity_grip/stream.py":"original_actor/stream.py",
                    "paper/continuity_acquisition/native_probe.py":"original_actor/native_probe.py",
                    "sim/sim_server.py":"original_actor/sim_server.py"}
    for key,val in dependencies.items():
        dst=code/val
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(repo/key,dst)
    resources = ["index.html","protocol.json","native_lock.json","results.json","calibration.json","remote_integrity.json"]
    files = [root/x for x in resources]
    for name in ("code","templates","source_measurements","native","receipts"):
        files += [p for p in (root/name).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    bundle = root/"native-pose-study.zip"
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(files):
            z.write(p,p.relative_to(root))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
    ix=root/"evidence.sha256"
    ix.write_text("".join(sha(p)+"  "+str(p.relative_to(root))+"\n" for p in sorted(files+[bundle])))
    receipt=dict(native=d["n"],paired_starts=len(d["checks"]),source_objects=8,
            exact_prewindow_all=sum(c["all_prewindow_prefixes"] for c in d["checks"]),
            angular_only_first_difference=sum(c["initial_difference_only_orientation"] for c in d["checks"]),
            rotated_ticks=sum(c["matched_angular_directions"] for c in d["checks"]),
            sham_extended_tail=sum(c["extended_sham_tail"] for c in d["checks"]),
            evidence_sha256=sha(ix),bundle_sha256=sha(bundle))
    (root/"verified.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    package(p.parse_args().root)
