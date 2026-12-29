"""Use the project's shared-account lifecycle for this dedicated training worker."""
import importlib.util
import sys


if __name__ == "__main__":
    operation = sys.argv[1]
    role = sys.argv[2] if len(sys.argv) > 2 else "training"
    if role not in {"training", "pretrained"}:
        raise ValueError(role)
    sys.argv = [__file__, operation, "policy"]
    spec = importlib.util.spec_from_file_location("project_workers", "artifacts/dec28/workers.py")
    workers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workers)
    workers.folder = workers.old.ROOT / "matched_dual" / ("worker" if role == "training" else "pretrained_worker")
    workers.folder.mkdir(parents=True, exist_ok=True)
    workers.receipt = workers.folder / "native_worker.json"
    workers.name = "aktok-matched-dual-" + role
    {"create": workers.create, "address": workers.addr, "retire": workers.retire}[operation]()
