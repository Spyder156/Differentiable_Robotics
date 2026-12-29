"""Use the project's shared-account lifecycle for this dedicated training worker."""
import importlib.util
import sys


if __name__ == "__main__":
    operation = sys.argv[1]
    sys.argv = [__file__, operation, "policy"]
    spec = importlib.util.spec_from_file_location("project_workers", "artifacts/dec28/workers.py")
    workers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workers)
    workers.folder = workers.old.ROOT / "matched_dual/worker"
    workers.folder.mkdir(parents=True, exist_ok=True)
    workers.receipt = workers.folder / "native_worker.json"
    workers.name = "aktok-matched-dual-training"
    {"create": workers.create, "address": workers.addr, "retire": workers.retire}[operation]()
