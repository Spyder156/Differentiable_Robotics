"""Manage the dedicated released-policy worker using the project's funded-account ledger."""
import importlib.util
from pathlib import Path
import sys

operation = sys.argv[1]
sys.argv = [__file__, operation, "policy"]
source = Path(__file__).resolve().parents[2] / "artifacts/dec28/workers.py"
spec = importlib.util.spec_from_file_location("care_workers", source)
workers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workers)
workers.folder = workers.old.ROOT / "care_study" / "workers" / "foundation"
workers.folder.mkdir(parents=True, exist_ok=True)
workers.receipt = workers.folder / "native_worker.json"
workers.name = "aktok-care-foundation-20261231"
{"create": workers.create, "address": workers.addr, "retire": workers.retire}[operation]()
