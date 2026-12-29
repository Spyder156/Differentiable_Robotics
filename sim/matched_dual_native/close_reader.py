"""Wait for named native streams, refresh all scores and verify the portable reader."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def close(root, units, cutoff):
    while time.time() < cutoff:
        memo = [subprocess.run(["systemctl", "--user", "is-active", u],
                               capture_output=True, text=True).stdout.strip() for u in units]
        if not set(memo) & {"active", "activating", "reloading", "deactivating"}:
            break
        time.sleep(3)
    else:
        raise TimeoutError("one or more native streams still active at archive cutoff")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    here = Path(__file__).resolve().parent
    for script, extra in (("score.py", []), ("lineage.py", []), ("event_alignment.py", []),
                          ("viewer.py", []), ("stories.py", []), ("seal.py", ["--final"]),
                          ("package_reader.py", [])):
        subprocess.run([sys.executable, str(here / script), str(root), *extra], env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--unit", action="append", default=[])
    p.add_argument("--cutoff", type=float, required=True)
    a = p.parse_args()
    close(a.root, a.unit, a.cutoff)
