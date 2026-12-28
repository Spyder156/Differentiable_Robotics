"""Use the project GraphQL lifecycle helper with an independent evidence-study receipt."""
import importlib.util
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    operation = sys.argv[1]
    if operation not in {"create", "address", "retire"}:
        raise ValueError(operation)
    if os.environ.get("AKTOK_WORKER_STUDY"):
        raise ValueError("Use the local study namespace without a role override.")
    sys.argv = [sys.argv[0], operation, "policy"]
    spec = importlib.util.spec_from_file_location("previous_worker", "artifacts/dec28/workers.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    folder = worker.old.ROOT / "overnight_physics" / "evidence" / "worker"
    folder.mkdir(parents=True, exist_ok=True)
    worker.folder = folder
    worker.receipt = folder / "native_worker.json"
    worker.name = "aktok-overnight-physics-evidence"
    {"create": worker.create, "address": worker.addr, "retire": worker.retire}[operation]()
