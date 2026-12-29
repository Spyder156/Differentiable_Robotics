"""Use the study's named RunPod worker and lifecycle ledger."""
import importlib.util
import sys

operation = sys.argv[1]
sys.argv = [sys.argv[0], operation, "recovery"]
spec = importlib.util.spec_from_file_location("workers", "artifacts/dec28/workers.py")
workers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workers)
workers.folder = workers.old.ROOT / "recovery_integration" / "mechanism" / "worker"
workers.folder.mkdir(exist_ok=True, parents=True)
workers.receipt = workers.folder / "native_worker.json"
workers.name = "aktok-recovery-integration-mechanism"
{"create": workers.create, "address": workers.addr, "retire": workers.retire}[operation]()
