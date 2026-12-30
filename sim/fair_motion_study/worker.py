"""Create and retire dedicated comparison workers through the project's ledger."""
import sys
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

operation, role = sys.argv[1:]
if role not in {"public-reference", "native", "credit", "models", "flow-expert", "pi-mini"}:
    raise ValueError(role)
sys.argv = [__file__, operation, "policy"]
source = Path(__file__).resolve().parents[2] / "artifacts/dec28/workers.py"
spec = spec_from_file_location("project_workers", source)
workers = module_from_spec(spec)
spec.loader.exec_module(workers)
workers.folder = workers.old.ROOT / "fair_motion" / "workers" / role
workers.folder.mkdir(parents=True, exist_ok=True)
workers.receipt = workers.folder / "native_worker.json"
workers.name = "aktok-fair-motion-" + role
{"create": workers.create, "address": workers.addr, "retire": workers.retire}[operation]()

