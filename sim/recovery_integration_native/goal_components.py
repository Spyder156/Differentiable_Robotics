"""Read the exact native task clauses whose truth values were recorded during physics."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys


def extract(root):
    sys.path.insert(0, str(root / "reference/code"))
    with contextlib.redirect_stdout(sys.stderr):
        from collect import BENCH, SUITES, get_libero_path
        from libero.libero.envs.bddl_utils import robosuite_parse_problem
        rows = json.loads((root / "protocol.json").read_text())["rows"]
        cases = {r["task_name"]: r for r in rows}
        result = {}
        for task, case in sorted(cases.items()):
            meta = case["meta"]
            official = BENCH[SUITES[meta["suite"]]]().get_task(meta["task"])
            path = Path(get_libero_path("bddl_files")) / official.problem_folder / official.bddl_file
            parsed = robosuite_parse_problem(os.fspath(path))
            result[task] = dict(instruction=official.language, condition_order=parsed["goal_state"],
                                official_bddl=official.bddl_file, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.root), indent=2))
