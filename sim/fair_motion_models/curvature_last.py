"""Resume the final independent seed and preserve all previously signed source checkpoints."""
import base64
import hashlib
import json
import subprocess
import time
from pathlib import Path

from mirror import BASE, REMOTE, write
from optional import optional_lane

HERE = Path(__file__).parent
ARCHIVE = BASE / "curvature"
REMOTE_DIR = "/tmp/fair_motion_models"


def main():
    inputs = [ARCHIVE / name for name in ("source.json", "resume_source.json", "compressed_source.json")]
    models = sorted(path for path in (ARCHIVE / "models").glob("*.json") if not path.name.startswith("family_"))
    inputs.extend(models)
    inputs.extend(path.with_suffix(".pt") for path in models)
    inputs.extend(path for path in (ARCHIVE / "replay").rglob("*") if path.is_file())
    manifest = dict(hashes={}, records={}, completed=[], original_source=json.loads(inputs[0].read_text()))
    for path in inputs:
        key = path.relative_to(ARCHIVE).as_posix()
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        manifest["hashes"][key] = digest
        if path.suffix != ".pt":
            manifest["records"][key] = base64.b64encode(raw).decode()
        elif path.parent == ARCHIVE / "models":
            receipt = json.loads(path.with_suffix(".json").read_text())
            assert receipt["weights"] == digest
            if receipt["steps"] == 9600:
                manifest["completed"].append(path.stem)
    assert len(models) == 17 and len(manifest["completed"]) == 5
    for name in ("compressed_bank.py", "curvature_resume.py", "curvature_last.py"):
        contents = (HERE / name).read_bytes()
        write(ARCHIVE / "code" / "device_recovery" / name, contents)
        subprocess.run(REMOTE + [f"cat > {REMOTE_DIR}/{name}"], input=contents, check=True)
    payload = json.dumps(manifest, separators=(",", ":")).encode()
    write(ARCHIVE / "device_manifest.json", payload)
    subprocess.run(REMOTE + [f"cat > {REMOTE_DIR}/curvature_device_manifest.json"], input=payload, check=True)
    with optional_lane():
        setup = """from pathlib import Path
from release_cache import retired_socket
from storage import SOCKET
import torch
p=Path('/tmp/fair_motion_curvature_v1.sock')
assert retired_socket(p) and not Path('curvature.verified').exists()
assert torch.cuda.mem_get_info()[0] > 4100000000
if p.exists(): p.rename(str(p)+'.closed_before_device_recovery')
"""
        subprocess.run(REMOTE + [f"cd {REMOTE_DIR} && python -"], input=setup.encode(), check=True)
        subprocess.run(REMOTE + [f"cd {REMOTE_DIR} && mkfifo -m 600 device_fifo && (nohup python -u curvature_resume.py --device-cache > device_recovery.log 2>&1 < device_fifo &)"], check=True)
        binary_keys = sorted(key for key in manifest["hashes"] if key.endswith(".pt"))
        with subprocess.Popen(REMOTE + [f"cd {REMOTE_DIR} && cat > device_fifo"], stdin=subprocess.PIPE) as transfer:
            for key in binary_keys:
                data = (ARCHIVE / key).read_bytes()
                transfer.stdin.write(len(data).to_bytes(8, "little"))
                transfer.stdin.write(data)
            transfer.stdin.close()
            assert transfer.wait() == 0
        subprocess.run(REMOTE + [f"cd {REMOTE_DIR} && test -p device_fifo && unlink device_fifo"], check=True)
        while not (ARCHIVE / "archive_verified.json").exists():
            time.sleep(10)
        for step in (600, 2400):
            path = ARCHIVE / "replay" / "models" / f"magnitude_stop_33_{step}.pt.comparison.json"
            assert json.loads(path.read_text())["same"]


if __name__ == "__main__":
    main()
