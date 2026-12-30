"""Release the borrowed native capacity only after the final independently replayed seed exits."""
import hashlib
import json
import subprocess
import time
from mirror import BASE, REMOTE, write


def main():
    root=BASE/"curvature"
    while not (root/"mailbox_verified.json").is_file():
        time.sleep(3)
    verified=json.loads((root/"archive_verified.json").read_text())
    assert verified["models/magnitude_stop_33_9600.pt"] == json.loads((root/"models"/"magnitude_stop_33_9600.json").read_text())["weights"]
    families=[root/"models"/f"family_{seed}_{steps}.json" for seed in (11,22,33) for steps in (600,2400,9600)]
    assert all(path.is_file() for path in families)
    for steps in (600,2400):
        comparison=json.loads((root/"replay"/"models"/f"magnitude_stop_33_{steps}.pt.comparison.json").read_text())
        assert comparison["same"] and comparison["original"] == comparison["replayed"]
    command="pgrep -f '^python -u curvature_resume.py --device-cache$'"
    while True:
        result=subprocess.run(REMOTE+[command],capture_output=True)
        if result.returncode==1:
            break
        if result.returncode!=0:
            time.sleep(5)
        else:
            time.sleep(2)
    event=dict(checkpoints=18, paired_families=len(families), released_at=time.time(),
               archive_sha256=hashlib.sha256((root/"archive_verified.json").read_bytes()).hexdigest(),
               exact_earlier_snapshots=[600,2400], final_stop33=verified["models/magnitude_stop_33_9600.pt"],
               closed="Only our original-pod literal-cutter trainer exited. The frozen small weight mailbox remains available.")
    buf=(json.dumps(event,indent=2)+"\n").encode()
    write(root/"training_released.json",buf)
    target=BASE/"credit"/"onpolicy"/"memory_handoff.released.json"
    if not target.exists():
        write(target,buf)


if __name__=="__main__":
    main()
